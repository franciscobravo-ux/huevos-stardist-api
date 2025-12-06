# app.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from stardist.models import StarDist2D
from csbdeep.utils import normalize

import numpy as np
import os
import cv2
from skimage.color import rgb2gray, rgb2hsv
from uuid import uuid4

# =========================================================
# CONFIGURACIÓN
# =========================================================

MODEL_NAME = "stardist_chrysoperla"
MODEL_BASEDIR = "models"

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Filtro de color/brillo para descartar feca/ruido
RED_HUE_LOW1   = 0.00
RED_HUE_HIGH1  = 0.06
RED_HUE_LOW2   = 0.94
RED_HUE_HIGH2  = 1.00
RED_FRACTION_THRESHOLD = 0.5
MIN_V_BRIGHT = 0.35

CONTOUR_THICKNESS = 4       # grosor del contorno
CONTOUR_COLOR = (255, 0, 0) # AZUL en BGR

# compresión para Telegram:
MAX_SIDE = 2000
JPEG_QUALITY = 80

# =========================================================
# CARGA DEL MODELO
# =========================================================

print("Cargando modelo StarDist...")
model = StarDist2D(None, name=MODEL_NAME, basedir=MODEL_BASEDIR)
print("Modelo cargado exitosamente ✔")

# =========================================================
# FUNCIONES
# =========================================================

def load_image_color_from_bytes(data: bytes):
    img_array = np.frombuffer(data, np.uint8)
    img_bgr = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("No se pudo decodificar la imagen.")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def prepare_gray_for_stardist(img_rgb: np.ndarray):
    return normalize(rgb2gray(img_rgb))

def postprocess_and_compress(img_rgb: np.ndarray) -> np.ndarray:
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    h,w = img_bgr.shape[:2]
    if max(h,w) > MAX_SIDE:
        scale = MAX_SIDE/max(h,w)
        img_bgr = cv2.resize(img_bgr,(int(w*scale),int(h*scale)),interpolation=cv2.INTER_AREA)

    return img_bgr

def detectar_huevos(img_rgb: np.ndarray):
    img_gray = prepare_gray_for_stardist(img_rgb)

    labels, _ = model.predict_instances(img_gray)

    instance_ids = np.unique(labels)
    instance_ids = instance_ids[instance_ids != 0]
    raw_instances = len(instance_ids)

    hsv = rgb2hsv(img_rgb/255)
    H,S,V = hsv[...,0],hsv[...,1],hsv[...,2]

    mask_red = (((H>=RED_HUE_LOW1)&(H<=RED_HUE_HIGH1)) | ((H>=RED_HUE_LOW2)&(H<=RED_HUE_HIGH2))) & (S>0.3)

    valid_ids = []
    for k in instance_ids:
        region = (labels==k)
        if region.sum()==0: continue

        if (mask_red[region].mean()>RED_FRACTION_THRESHOLD) or (V[region].mean()<MIN_V_BRIGHT):
            continue
        valid_ids.append(k)

    egg_count = len(valid_ids)
    discarded = raw_instances-egg_count
    discarded_pct = (discarded/raw_instances*100) if raw_instances>0 else 0

    # Dibujo de contorno AZUL
    output = img_rgb.copy()
    for inst_id in valid_ids:
        mask=(labels==inst_id).astype(np.uint8)*255
        contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        bgr = cv2.cvtColor(output,cv2.COLOR_RGB2BGR)
        cv2.drawContours(bgr,contours,-1,CONTOUR_COLOR,CONTOUR_THICKNESS)
        output=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)

    return egg_count,output,raw_instances,discarded,discarded_pct

def save_processed_image(img_rgb,image_id:str)->str:
    img_bgr=postprocess_and_compress(img_rgb)
    path=os.path.join(RESULTS_DIR,f"{image_id}.jpg")
    cv2.imwrite(path,img_bgr,[cv2.IMWRITE_JPEG_QUALITY,JPEG_QUALITY])
    return path

# =========================================================
# API
# =========================================================

app = FastAPI(title="API Huevos Chrysoperla",version="2.0")

@app.post("/predict")
async def predict(file:UploadFile=File(...)):
    try:
        img=load_image_color_from_bytes(await file.read())
        egg,processed,raw,discarded,pct=detectar_huevos(img)

        image_id=str(uuid4())
        save_processed_image(processed,image_id)

        return {
            "egg_count":egg,
            "raw_instances":raw,
            "discarded_instances":discarded,
            "discarded_pct":round(pct,2),
            "image_id":image_id,
            "image_endpoint":f"/image/{image_id}"
        }
    except Exception as e:
        raise HTTPException(500,str(e))

@app.get("/image/{image_id}")
def get_image(image_id:str):
    path=os.path.join(RESULTS_DIR,f"{image_id}.jpg")
    if not os.path.exists(path):
        raise HTTPException(404,"Imagen no encontrada")
    return FileResponse(path,media_type="image/jpeg")

# =========================================================
# EJECUCIÓN
# =========================================================

if __name__=="__main__":
    import uvicorn
    uvicorn.run("app:app",host="0.0.0.0",port=8000,reload=True)
