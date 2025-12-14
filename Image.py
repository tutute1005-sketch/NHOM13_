import math
import cv2
import numpy as np
import Preprocess

# ================== THAM SỐ ==================
ADAPTIVE_THRESH_BLOCK_SIZE = 19
ADAPTIVE_THRESH_WEIGHT = 9

Min_char = 0.01
Max_char = 0.09

RESIZED_IMAGE_WIDTH = 20
RESIZED_IMAGE_HEIGHT = 30

# ================== HÀM HIỂN THỊ ẢNH THU NHỎ ==================
def show(img, title, scale=0.5):
    img_show = cv2.resize(img, None, fx=scale, fy=scale)
    cv2.imshow(title, img_show)

# ================== HÀM DỪNG THEO BƯỚC ==================
def wait_step(title):
    print("\n---", title, "---")
    cv2.waitKey(0)

# ================== ĐỌC ẢNH ==================
img = cv2.imread("data/image/1.jpg")
if img is None:
    print("Khong doc duoc anh")
    exit()

img = cv2.resize(img, (1920, 1080))
show(img, "Buoc 1 - Anh goc", 0.4)
wait_step("Buoc 1: Anh goc")

# ================== LOAD KNN ==================
npaClassifications = np.loadtxt("classifications.txt", np.float32)
npaFlattenedImages = np.loadtxt("flattened_images.txt", np.float32)
npaClassifications = npaClassifications.reshape((npaClassifications.size, 1))

kNearest = cv2.ml.KNearest_create()
kNearest.train(npaFlattenedImages, cv2.ml.ROW_SAMPLE, npaClassifications)

print("KNN model da duoc nap")

# ================== TIỀN XỬ LÝ ==================
imgGray, imgThresh = Preprocess.preprocess(img)
show(imgThresh, "Buoc 2 - Threshold", 0.5)
wait_step("Buoc 2: Tien xu ly")

# ================== EDGE + DILATE ==================
canny = cv2.Canny(imgThresh, 250, 255)
kernel = np.ones((3, 3), np.uint8)
dilated = cv2.dilate(canny, kernel, iterations=1)

show(dilated, "Buoc 3 - Edge + Dilate", 0.5)
wait_step("Buoc 3: Phat hien bien")

# ================== TÌM CONTOUR BIỂN SỐ ==================
contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

screenCnts = []
for c in contours:
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.06 * peri, True)
    if len(approx) == 4:
        screenCnts.append(approx)

if not screenCnts:
    print("Khong tim thay bien so")
    exit()

# ================== XỬ LÝ TỪNG BIỂN ==================
for idx, screenCnt in enumerate(screenCnts, start=1):

    img_draw = img.copy()
    cv2.drawContours(img_draw, [screenCnt], -1, (0, 255, 0), 3)
    show(img_draw, f"Buoc 4 - Bien so {idx}", 0.4)
    wait_step(f"Buoc 4: Khoanh vung bien so {idx}")

    # ================== TÍNH GÓC XOAY ==================
    pts = screenCnt.reshape(4, 2)
    pts = sorted(pts, key=lambda x: x[1])

    (x1, y1), (x2, y2) = pts[0], pts[1]
    doi = abs(y1 - y2)
    ke = abs(x1 - x2)
    angle = math.degrees(math.atan2(doi, ke))

    # ================== CẮT BIỂN ==================
    mask = np.zeros(imgGray.shape, np.uint8)
    cv2.drawContours(mask, [screenCnt], 0, 255, -1)

    ys, xs = np.where(mask == 255)
    topx, topy = np.min(ys), np.min(xs)
    bottomx, bottomy = np.max(ys), np.max(xs)

    roi = img[topx:bottomx, topy:bottomy]
    roiThresh = imgThresh[topx:bottomx, topy:bottomy]

    center = ((bottomy - topy) / 2, (bottomx - topx) / 2)
    rot = cv2.getRotationMatrix2D(center, angle, 1.0)

    roi = cv2.warpAffine(roi, rot, (bottomy - topy, bottomx - topx))
    roiThresh = cv2.warpAffine(roiThresh, rot, (bottomy - topy, bottomx - topx))

    roi = cv2.resize(roi, None, fx=3, fy=3)
    roiThresh = cv2.resize(roiThresh, None, fx=3, fy=3)

    show(roi, "Buoc 5 - Bien so sau xoay", 0.6)
    wait_step("Buoc 5: Can chinh bien so")

    # ================== TÁCH KÝ TỰ ==================
    kernel3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mor = cv2.morphologyEx(roiThresh, cv2.MORPH_DILATE, kernel3)

    show(mor, "Buoc 6 - Tach ky tu", 0.6)
    wait_step("Buoc 6: Tach ky tu")

    # ================== LỌC & NHẬN DẠNG ==================
    height, width = roi.shape[:2]
    roiarea = height * width

    char_x = []
    char_map = {}
    first_line = ""
    second_line = ""

    contChars, _ = cv2.findContours(mor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for i, c in enumerate(contChars):
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        ratio = w / h

        if Min_char * roiarea < area < Max_char * roiarea and 0.25 < ratio < 0.7:
            char_x.append(x)
            char_map[x] = i

    for x in sorted(char_x):
        c = contChars[char_map[x]]
        x, y, w, h = cv2.boundingRect(c)

        char_img = mor[y:y+h, x:x+w]
        char_img = cv2.resize(char_img, (RESIZED_IMAGE_WIDTH, RESIZED_IMAGE_HEIGHT))
        char_img = char_img.reshape((1, RESIZED_IMAGE_WIDTH * RESIZED_IMAGE_HEIGHT))
        char_img = np.float32(char_img)

        _, result, _, _ = kNearest.findNearest(char_img, k=3)
        ch = chr(int(result[0][0]))

        if y < height / 3:
            first_line += ch
        else:
            second_line += ch

        cv2.rectangle(roi, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(roi, ch, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    show(roi, "Buoc 7 - Ket qua", 0.6)
    wait_step("Buoc 7: Ket qua nhan dang")

    print("\n>>> BIEN SO:", first_line, "-", second_line)

# ================== KẾT THÚC ==================
show(img, "Tong the", 0.35)
wait_step("Hoan thanh")
cv2.destroyAllWindows()
