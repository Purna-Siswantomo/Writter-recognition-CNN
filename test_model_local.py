import argparse
import logging
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
logging.getLogger("tensorflow").setLevel(logging.ERROR)

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DIGIT_MODEL = BASE_DIR / "results" / "model_digit_cnn.h5"
DEFAULT_LETTER_MODEL = BASE_DIR / "results" / "model_letter_cnn.h5"
LETTER_CHARS = [chr(ord("A") + i) for i in range(26)]


def load_models(digit_model_path, letter_model_path):
    digit_model_path = Path(digit_model_path)
    letter_model_path = Path(letter_model_path)

    if not digit_model_path.exists():
        raise FileNotFoundError(f"Model digit tidak ditemukan: {digit_model_path}")
    if not letter_model_path.exists():
        raise FileNotFoundError(f"Model huruf tidak ditemukan: {letter_model_path}")

    model_digit = keras.models.load_model(digit_model_path, compile=False)
    model_letter = keras.models.load_model(letter_model_path, compile=False)
    return model_digit, model_letter


def segment_characters(img_input, show_steps=False):
    if isinstance(img_input, (str, Path)):
        img_bgr = cv2.imread(str(img_input))
        if img_bgr is None:
            raise FileNotFoundError(f"Gambar tidak bisa dibaca: {img_input}")
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img_input.copy()
        if len(img_gray.shape) == 3:
            img_gray = cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)

    h, w = img_gray.shape
    if w > 1200:
        img_gray = cv2.resize(img_gray, (1200, int(h * 1200 / w)))

    img_blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
    _, img_thresh = cv2.threshold(
        img_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    img_dil = cv2.dilate(img_thresh, kernel, iterations=1)
    contours, _ = cv2.findContours(img_dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    pad = 4
    bboxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 50]
    bboxes = sorted(bboxes, key=lambda b: b[0])

    char_imgs = []
    for x, y, bw, bh in bboxes:
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(img_gray.shape[1], x + bw + pad)
        y2 = min(img_gray.shape[0], y + bh + pad)
        crop = img_thresh[y1:y2, x1:x2]
        resized = cv2.resize(crop, (28, 28), interpolation=cv2.INTER_AREA)
        char_imgs.append(resized)

    if show_steps:
        fig, axes = plt.subplots(1, 4, figsize=(16, 3))
        img_boxes = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
        for x, y, bw, bh in bboxes:
            cv2.rectangle(
                img_boxes,
                (x - pad, y - pad),
                (x + bw + pad, y + bh + pad),
                (0, 255, 0),
                2,
            )
        images = [img_gray, img_blur, img_thresh, img_boxes]
        titles = [
            "Grayscale",
            "Blur/Denoise",
            "Threshold Otsu",
            f"Segmentasi ({len(bboxes)} karakter)",
        ]
        for ax, image, title in zip(axes, images, titles):
            ax.imshow(image, cmap="gray" if len(image.shape) == 2 else None)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        plt.tight_layout()
        plt.show()

    return char_imgs, bboxes


def predict_chars(char_imgs, model_digit, model_letter):
    results = []
    for img in char_imgs:
        inp = img.astype("float32") / 255.0
        inp = inp.reshape(1, 28, 28, 1)
        p_digit = model_digit.predict(inp, verbose=0)[0]
        p_letter = model_letter.predict(inp, verbose=0)[0]

        if p_digit.max() >= p_letter.max():
            results.append({"char": str(np.argmax(p_digit)), "conf": float(p_digit.max()), "img": img})
        else:
            results.append(
                {
                    "char": LETTER_CHARS[int(np.argmax(p_letter))],
                    "conf": float(p_letter.max()),
                    "img": img,
                }
            )
    return results


def recognize_text(img_input, model_digit, model_letter, label="Tulisan", show=True):
    print(f"Proses pengenalan: {label}")
    char_imgs, _ = segment_characters(img_input, show_steps=show)
    if not char_imgs:
        print("Tidak ada karakter terdeteksi.")
        return ""

    results = predict_chars(char_imgs, model_digit, model_letter)
    text = "".join(result["char"] for result in results)
    avg_conf = float(np.mean([result["conf"] for result in results]))

    print("Teks     :", text)
    print("Karakter :", len(results))
    print("Avg conf :", round(avg_conf * 100, 2), "%")

    if show:
        n = len(results)
        fig, axes = plt.subplots(2, n, figsize=(max(n * 1.3, 5), 4))
        if n == 1:
            axes = np.array(axes).reshape(2, 1)

        for i, result in enumerate(results):
            axes[0, i].imshow(result["img"], cmap="gray")
            axes[0, i].axis("off")
            axes[1, i].text(
                0.5,
                0.62,
                result["char"],
                ha="center",
                va="center",
                fontsize=18,
                fontweight="bold",
                color="blue",
            )
            axes[1, i].text(
                0.5,
                0.18,
                f"{result['conf'] * 100:.1f}%",
                ha="center",
                va="center",
                fontsize=8,
                color="gray",
            )
            axes[1, i].axis("off")

        plt.suptitle(f'Hasil: "{text}" | Avg conf: {avg_conf * 100:.1f}%')
        plt.tight_layout()
        plt.show()

    return text


def make_sim_image(text, width=700, height=120):
    img = np.ones((height, width), np.uint8) * 255
    noise = np.random.randint(0, 10, img.shape, np.uint8)
    img = cv2.subtract(img, noise)
    font = cv2.FONT_HERSHEY_SIMPLEX
    x_pos = 20

    for ch in text:
        if ch == " ":
            x_pos += 35
            continue
        y_var = int(np.random.randint(-4, 4))
        cv2.putText(img, ch, (x_pos, 82 + y_var), font, 2.2, 0, 3, cv2.LINE_AA)
        (char_width, _), _ = cv2.getTextSize(ch, font, 2.2, 3)
        x_pos += char_width + int(np.random.randint(6, 14))

    return img


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test model CNN tulisan tangan secara local tanpa menjalankan notebook."
    )
    parser.add_argument("--image", type=str, help="Path gambar tulisan tangan asli.")
    parser.add_argument("--folder", type=str, help="Folder berisi gambar test.")
    parser.add_argument("--simulate", type=str, help="Teks simulasi untuk diuji, contoh: \"BUDI 123\".")
    parser.add_argument("--label", type=str, default="Test Local", help="Label tampilan hasil.")
    parser.add_argument("--digit-model", type=str, default=str(DEFAULT_DIGIT_MODEL))
    parser.add_argument("--letter-model", type=str, default=str(DEFAULT_LETTER_MODEL))
    parser.add_argument("--no-show", action="store_true", help="Jalankan tanpa popup matplotlib.")
    return parser.parse_args()


def main():
    args = parse_args()
    model_digit, model_letter = load_models(args.digit_model, args.letter_model)

    if args.folder:
        folder = Path(args.folder)
        if not folder.exists():
            raise FileNotFoundError(f"Folder test tidak ditemukan: {folder}")

        image_paths = sorted(
            path for path in folder.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        if not image_paths:
            raise FileNotFoundError(f"Tidak ada gambar di folder: {folder}")

        for image_path in image_paths:
            recognize_text(
                image_path,
                model_digit=model_digit,
                model_letter=model_letter,
                label=image_path.name,
                show=not args.no_show,
            )
            print("-" * 40)
        return

    if args.image:
        img_input = Path(args.image)
    elif args.simulate:
        width = max(420, 70 * len(args.simulate))
        img_input = make_sim_image(args.simulate.upper(), width=width)
    else:
        img_input = make_sim_image("PURNAMA 220102030", width=900)
        print("Tidak ada --image atau --simulate, memakai input simulasi default.")

    recognize_text(
        img_input,
        model_digit=model_digit,
        model_letter=model_letter,
        label=args.label,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
