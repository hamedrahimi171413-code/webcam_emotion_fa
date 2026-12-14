#pip install deepface opencv-python tf-keras
#pip install deepface opencv-python pillow arabic-reshaper python-bidi tf-keras
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import arabic_reshaper
from bidi.algorithm import get_display
from deepface import DeepFace

# ۱. دیکشنری ترجمه احساسات انگلیسی به فارسی
FA_EMOTIONS = {
    'angry': 'عصبانی',
    'disgust': 'بیزار / چندش',
    'fear': 'ترسیده',
    'happy': 'خوشحال',
    'sad': 'غمگین',
    'surprise': 'شگفت‌زده',
    'neutral': 'خنثی / معمولی'
}

def put_persian_text(img, text, position, font_size=28, color=(0, 255, 0)):
    """
    تابع کمکی برای نوشتن متن فارسی خوانا و صحیح روی تصویر OpenCV
    """
    # اصلاح جهت و اتصال حروف فارسی
    reshaped_text = arabic_reshaper.reshape(text)
    bidi_text = get_display(reshaped_text)

    # تبدیل فرمت OpenCV (BGR) به PIL (RGB)
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    # بارگذاری فونت استاندارد ویندوز (Arial) یا فونت پیش‌فرض
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()

    # نوشتن متن روی تصویر
    draw.text(position, bidi_text, font=font, fill=color)

    # تبدیل مجدد به فرمت OpenCV
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


# ۲. روشن کردن وبکم (0 دوربین اصلی لپ‌تاپ است)
cap = cv2.VideoCapture(0)

# ۳. استفاده از Haar Cascade اوپن‌سی‌وی برای تشخیص سریع کادر صورت
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# متغیرهایی برای روان ماندن اجرا (تحلیل هر چند فریم یک‌بار)
frame_count = 0
current_emotion_fa = "در حال تحلیل..."

print("وبکم در حال اجرا است. برای خروج دکمه q را بزنید.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # آینه‌ای کردن تصویر برای راحتی دیدن کاربر
    frame = cv2.flip(frame, 1)
    frame_count += 1

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

    for (x, y, w, h) in faces:
        # کشیدن مربع سبز دور صورت
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # برای اینکه وبکم لگ نزند و رم اشغال نشود، تحلیل عمیق را هر ۱۰ فریم یک‌بار انجام می‌دهیم
        if frame_count % 10 == 0:
            try:
                face_crop = frame[y:y+h, x:x+w]
                # اجرای تحلیل مدل روی صورت بریده‌شده
                res = DeepFace.analyze(face_crop, actions=['emotion'], enforce_detection=False)
                dominant_en = res[0]['dominant_emotion']
                # تبدیل احساس به فارسی
                current_emotion_fa = FA_EMOTIONS.get(dominant_en, dominant_en)
            except Exception:
                pass

        # نوشتن نام حس به زبان فارسی بالای مربع صورت
        text_pos = (x, max(10, y - 35))
        frame = put_persian_text(frame, current_emotion_fa, position=text_pos, font_size=26, color=(0, 255, 0))

    # نمایش تصویر
    cv2.imshow("تشخیص احساسات چهره (زنده)", frame)

    # کلید q برای خروج
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
