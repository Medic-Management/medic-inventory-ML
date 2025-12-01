from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import joblib
import json
import numpy as np
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Medic Inventory ML Service",
    description="Servicio de Machine Learning para predicciones de inventario farmacéutico",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "http://localhost:8080"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS_DIR = Path(__file__).parent / "models"

models = {}
metadata = {}

def load_models():
    try:
        models['picos_demanda'] = joblib.load(MODELS_DIR / 'rf_picos_demanda.joblib')
        with open(MODELS_DIR / 'rf_picos_demanda_meta.json', 'r') as f:
            metadata['picos_demanda'] = json.load(f)
        logger.info(" Modelo de picos de demanda cargado")

        models['riesgo_venc'] = joblib.load(MODELS_DIR / 'rf_riesgo_venc_proxy.joblib')
        with open(MODELS_DIR / 'rf_riesgo_venc_proxy_meta.json', 'r') as f:
            metadata['riesgo_venc'] = json.load(f)
        logger.info(" Modelo de riesgo de vencimiento cargado")

        logger.info("=€ Todos los modelos cargados exitosamente")

    except Exception as e:
        logger.error(f"L Error cargando modelos: {str(e)}")
        raise

load_models()


class ProductoFeatures(BaseModel):
    producto_id: int = Field(..., description="ID del producto")
    nombre: str = Field(..., description="Nombre del producto")
    total: float = Field(..., description="Stock total actual")
    desabastecidox: Optional[float] = Field(0, description="Indicador de desabastecimiento")
    substockx: Optional[float] = Field(0, description="Indicador de substock")
    dispo: float = Field(..., description="Disponibilidad")
    sobrestock_pct: Optional[float] = Field(0, description="Porcentaje de sobrestock")
    prob_stock_pct: float = Field(..., description="Probabilidad de stock")
    prob_stock_pct_lag1: Optional[float] = Field(None, description="Prob stock mes anterior")
    prob_stock_pct_diff1: Optional[float] = Field(None, description="Diferencia prob stock")
    prob_stock_pct_ma3: Optional[float] = Field(None, description="Media móvil 3 meses")
    mes: int = Field(..., ge=1, le=12, description="Mes (1-12)")


class PicoDemandaRequest(BaseModel):
    productos: List[ProductoFeatures] = Field(..., description="Lista de productos a evaluar")


class RiesgoVencimientoRequest(BaseModel):
    productos: List[ProductoFeatures] = Field(..., description="Lista de productos a evaluar")


class PrediccionPicoDemanda(BaseModel):
    producto_id: int
    nombre: str
    tiene_pico_demanda: bool
    probabilidad: float = Field(..., ge=0, le=1, description="Probabilidad de pico (0-1)")
    nivel_riesgo: str = Field(..., description="ALTO, MEDIO, BAJO")
    recomendacion: str


class PrediccionRiesgoVencimiento(BaseModel):
    producto_id: int
    nombre: str
    tiene_riesgo: bool
    probabilidad: float = Field(..., ge=0, le=1, description="Probabilidad de vencer (0-1)")
    nivel_riesgo: str = Field(..., description="ALTO, MEDIO, BAJO")
    recomendacion: str


class PicoDemandaResponse(BaseModel):
    total_productos: int
    productos_con_pico: int
    predicciones: List[PrediccionPicoDemanda]


class RiesgoVencimientoResponse(BaseModel):
    total_productos: int
    productos_en_riesgo: int
    predicciones: List[PrediccionRiesgoVencimiento]


def preparar_features_picos(producto: ProductoFeatures) -> np.ndarray:
    features = metadata['picos_demanda']['features']

    prob_lag1 = producto.prob_stock_pct_lag1 if producto.prob_stock_pct_lag1 is not None else producto.prob_stock_pct
    prob_diff1 = producto.prob_stock_pct_diff1 if producto.prob_stock_pct_diff1 is not None else 0
    prob_ma3 = producto.prob_stock_pct_ma3 if producto.prob_stock_pct_ma3 is not None else producto.prob_stock_pct

    data = {
        'TOTAL': producto.total,
        'DESABASTECIDOX': producto.desabastecidox,
        'SUBSTOCKX': producto.substockx,
        'DISPO': producto.dispo,
        'PROB_STOCK_PCT': producto.prob_stock_pct,
        'PROB_STOCK_PCT_lag1': prob_lag1,
        'PROB_STOCK_PCT_diff1': prob_diff1,
        'PROB_STOCK_PCT_ma3': prob_ma3,
        'MES': producto.mes
    }

    return np.array([[data[f] for f in features]])


def preparar_features_riesgo(producto: ProductoFeatures) -> np.ndarray:
    features = metadata['riesgo_venc']['features']

    prob_lag1 = producto.prob_stock_pct_lag1 if producto.prob_stock_pct_lag1 is not None else producto.prob_stock_pct
    prob_diff1 = producto.prob_stock_pct_diff1 if producto.prob_stock_pct_diff1 is not None else 0
    prob_ma3 = producto.prob_stock_pct_ma3 if producto.prob_stock_pct_ma3 is not None else producto.prob_stock_pct

    data = {
        'TOTAL': producto.total,
        'SOBRESTOCK_PCT': producto.sobrestock_pct,
        'PROB_STOCK_PCT': producto.prob_stock_pct,
        'DISPO': producto.dispo,
        'PROB_STOCK_PCT_lag1': prob_lag1,
        'PROB_STOCK_PCT_diff1': prob_diff1,
        'PROB_STOCK_PCT_ma3': prob_ma3,
        'MES': producto.mes
    }

    return np.array([[data[f] for f in features]])


def clasificar_nivel_riesgo(probabilidad: float) -> str:
    if probabilidad >= 0.7:
        return "ALTO"
    elif probabilidad >= 0.4:
        return "MEDIO"
    else:
        return "BAJO"


@app.get("/")
async def root():
    return {
        "service": "Medic Inventory ML Service",
        "version": "1.0.0",
        "status": "running",
        "models_loaded": list(models.keys())
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models": {
            "picos_demanda": "loaded" if 'picos_demanda' in models else "not loaded",
            "riesgo_venc": "loaded" if 'riesgo_venc' in models else "not loaded"
        }
    }


@app.post("/predict/picos-demanda", response_model=PicoDemandaResponse)
async def predecir_picos_demanda(request: PicoDemandaRequest):
    try:
        predicciones = []
        productos_con_pico = 0

        for producto in request.productos:
            X = preparar_features_picos(producto)

            pred_class = models['picos_demanda'].predict(X)[0]
            pred_proba = models['picos_demanda'].predict_proba(X)[0]

            probabilidad = float(pred_proba[1]) if len(pred_proba) > 1 else float(pred_proba[0])
            tiene_pico = bool(pred_class == 1)

            if tiene_pico:
                productos_con_pico += 1

            nivel = clasificar_nivel_riesgo(probabilidad)

            if nivel == "ALTO":
                recomendacion = f"=% URGENTE: Aumentar stock en 50-100%. Alta demanda proyectada."
            elif nivel == "MEDIO":
                recomendacion = f"  ATENCIÓN: Considerar aumento de stock del 20-50%."
            else:
                recomendacion = f" OK: Mantener nivel de stock actual."

            predicciones.append(PrediccionPicoDemanda(
                producto_id=producto.producto_id,
                nombre=producto.nombre,
                tiene_pico_demanda=tiene_pico,
                probabilidad=probabilidad,
                nivel_riesgo=nivel,
                recomendacion=recomendacion
            ))

        return PicoDemandaResponse(
            total_productos=len(request.productos),
            productos_con_pico=productos_con_pico,
            predicciones=predicciones
        )

    except Exception as e:
        logger.error(f"Error en predicción de picos: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error en predicción: {str(e)}")


@app.post("/predict/riesgo-vencimiento", response_model=RiesgoVencimientoResponse)
async def predecir_riesgo_vencimiento(request: RiesgoVencimientoRequest):
    try:
        predicciones = []
        productos_en_riesgo = 0

        for producto in request.productos:
            X = preparar_features_riesgo(producto)

            pred_class = models['riesgo_venc'].predict(X)[0]
            pred_proba = models['riesgo_venc'].predict_proba(X)[0]

            probabilidad = float(pred_proba[1]) if len(pred_proba) > 1 else float(pred_proba[0])
            tiene_riesgo = bool(pred_class == 1)

            if tiene_riesgo:
                productos_en_riesgo += 1

            nivel = clasificar_nivel_riesgo(probabilidad)

            if nivel == "ALTO":
                recomendacion = f"=¨ CRÍTICO: Aplicar descuento 30-50% o promoción urgente."
            elif nivel == "MEDIO":
                recomendacion = f"  ALERTA: Considerar promoción o descuento del 15-30%."
            else:
                recomendacion = f" OK: Rotación normal, sin riesgo de vencimiento."

            predicciones.append(PrediccionRiesgoVencimiento(
                producto_id=producto.producto_id,
                nombre=producto.nombre,
                tiene_riesgo=tiene_riesgo,
                probabilidad=probabilidad,
                nivel_riesgo=nivel,
                recomendacion=recomendacion
            ))

        return RiesgoVencimientoResponse(
            total_productos=len(request.productos),
            productos_en_riesgo=productos_en_riesgo,
            predicciones=predicciones
        )

    except Exception as e:
        logger.error(f"Error en predicción de riesgo: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error en predicción: {str(e)}")


@app.get("/models/info")
async def get_models_info():
    return {
        "picos_demanda": {
            "features": metadata['picos_demanda']['features'],
            "model_type": "RandomForestClassifier",
            "loaded": True
        },
        "riesgo_vencimiento": {
            "features": metadata['riesgo_venc']['features'],
            "target": metadata['riesgo_venc'].get('target', 'risk_venc_proxy_next'),
            "model_type": "RandomForestClassifier",
            "loaded": True
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000, log_level="info")
