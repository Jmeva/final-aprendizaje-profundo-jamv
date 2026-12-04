"""Funciones del proyecto final de Aprendizaje Profundo (regularización y generalización en Fashion-MNIST).

Módulos:
    reproducibilidad: semillas y selección del dispositivo.
    datos: descarga, split, normalización, subconjuntos de pocos datos, aumento y cargadores.
    metricas: normas, pérdida y accuracy, calibración (ECE) y matriz de confusión.
    entrenamiento: optimizadores, una época de entrenamiento, predicción y bucle completo con mediciones.
    reportes: tabla resumen y comparación de configuraciones.
    graficas: estilo, curvas, diagramas de confiabilidad y matriz de confusión.

Lo que define el experimento (hiperparámetros, modelo, configuración y orden del protocolo)
vive en notebooks/proyecto_final.ipynb; aquí solo está la mecánica.
"""
