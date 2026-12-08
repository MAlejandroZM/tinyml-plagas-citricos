# Datos

Los conjuntos completos no se incluyen en el repositorio por su tamaño y porque
pertenecen a sus autores. Aquí están los enlaces y lo que sí viene incluido.

## Lo que viene incluido

| Archivo | Contenido |
|---|---|
| `imagenes_prueba/` | Las 45 hojas de prueba de la partición de la semilla 42 (15 de ácaro de Texas, 15 de minador y 15 sanas), ya recortadas y llevadas a 640×640. Son las que usan la validación en la placa, la página de demostración y la hoja de impresión |
| `entradas_prueba_160_tf.npz` | Esas 45 imágenes ya reducidas a 160×160 con `tf.image.resize`, exactamente como entran al modelo. Las usa `validar_giros_xiao.py` |
| `pruebas_impresas/clave_hoja_plagas.csv` | Clave de las 12 imágenes de la hoja de impresión (semilla 7) |
| `split_test.csv` | Las 312 imágenes de prueba del conjunto de limones (fase de validación) |

La partición completa de las 300 hojas de CitrusUAT con las 10 semillas está en
`resultados/plagas/nb08_v2/particion.csv`.

## Conjuntos completos

### CitrusUAT (aplicación final)

W. Gómez-Flores, J. J. Garza-Saldaña y S. E. Varela-Fuentes, «CitrusUAT: A
dataset of orange *Citrus sinensis* leaves for abnormality detection using
image analysis techniques», *Data in Brief*, vol. 52, 109908, 2024.
https://doi.org/10.1016/j.dib.2023.109908

- Descarga: Zenodo, https://doi.org/10.5281/zenodo.8294078 (`CitrusUAT_dataset.zip`,
  1.89 GB, MD5 `a0e11bc52508dfc816628b6cbc240cd6`).
- Licencia: CC BY 4.0.
- Se usan tres categorías con 100 imágenes cada una: *Texas mite*, *Citrus
  leafminer* y *Healthy*.

El cuaderno `08_plagas_citrusuat.ipynb` lo descarga, verifica la suma MD5,
recorta cada hoja con su máscara, la centra en un cuadro de 640×640 rellenado
con el color mediano del fondo y guarda el resultado en
`MyDrive/citrusuat_plagas/imagenes/`. Para trabajar en la computadora, esa
carpeta se copia en `citrusuat_local/citrusuat_plagas/` (está en `.gitignore`).

### Hojas de naranjo de Mendeley (primer intento, descartado)

Y. R. Emon, M. T. Ahad y G. Rabbany, «Multi-format open-source sweet orange
leaf dataset for disease detection, classification, and analysis», *Data in
Brief*, vol. 55, 110713, 2024. https://doi.org/10.1016/j.dib.2024.110713

- Descarga: Mendeley Data, https://doi.org/10.17632/f7cr74mwpj.1 (unos 5 GB).
- Licencia: CC BY 4.0.
- Se usaron las imágenes *Converted* de cochinilla harinosa, mosca blanca
  espinosa y hoja sana. Los cuadernos 06 y 07 muestran por qué se descartó:
  las fotos provienen de muy pocas hojas.

### Lemon Quality Dataset (fase de validación)

Kaggle, usuario yusufemir: https://www.kaggle.com/datasets/yusufemir/lemon-quality-dataset

- Licencia: CC0 (dominio público).
- Se usaron las clases `good_quality` (1,125) y `bad_quality` (951), sin
  `empty_background`. Para los programas de `herramientas/`, se colocan en
  `datos/lemon_dataset/good_quality/` y `datos/lemon_dataset/bad_quality/`.

## Licencia de las imágenes incluidas

Las imágenes de `imagenes_prueba/` y `entradas_prueba_160_tf.npz` se derivan de
CitrusUAT (CC BY 4.0, © sus autores): se recortaron con la máscara de cada hoja,
se centraron en un fondo uniforme y se redimensionaron.
