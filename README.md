# LSP Trainer

Aplicación educativa experimental para practicar gestos básicos de Lengua de Señas Peruana (LSP) con Python, OpenCV y MediaPipe.

> Importante: el proyecto está orientado a LSP. No usa ASL como sustituto. Las señas que no tienen referencia LSP validada quedan marcadas como pendientes para evitar falsas detecciones.

## Ejecutar

```bash
pip install -r requirements.txt
python main.py
```

También se mantiene el punto de entrada original:

```bash
python abecedario_final.py
```

## Modos de la aplicación

- `APRENDER`: muestra referencia + cámara + correcciones por dedo.
- `PRACTICAR`: muestra la referencia y pide realizar la seña.
- `EVALUACION`: pide una seña sin asumir que la referencia visual sea suficiente para señas dinámicas.

## Controles

- `L`: letras
- `N`: números
- `P`: palabras
- `M`: modo aprendizaje
- `T`: practicar
- `E`: evaluación
- `R`: repetir gesto actual
- `C`: limpiar estadísticas
- `SPACE`: comprobar seña actual
- `ENTER`: siguiente gesto
- `BACKSPACE`: volver al gesto anterior
- `ESC`: salir

## Gestos iniciales

### Implementados con reglas geométricas normalizadas

- Letras: A, B, C, D, E y F.
- Números: 1, 2, 3, 4, 5, 6, 7, 8 y 9.
- Palabras estáticas iniciales: BIEN y MAL.

### Pendientes de referencia LSP validada

- HOLA
- ADIÓS

Las señas dinámicas no se reconocen automáticamente hasta contar con una referencia LSP validada o muestras reales. El sistema muestra `PENDIENTE` o `DESCONOCIDO` en vez de inventar una detección.

## Referencias visuales

Coloca imágenes validadas en `assets/signs/` con estos nombres:

```text
A.png, B.png, C.png, D.png, E.png, F.png
1.png, 2.png, 3.png, 4.png, 5.png, 6.png, 7.png, 8.png, 9.png
HOLA.png, ADIOS.png, BIEN.png, MAL.png
```

Si una imagen no existe, la interfaz muestra un placeholder de referencia pendiente. La imagen adjunta o cualquier imagen externa debe tratarse solo como referencia visual/diseño hasta validarla como LSP.

## Cómo agregar una nueva seña

1. Agrega una entrada en `data/gestures.py` dentro de `GESTURES`.
2. Define categoría, número de manos, tipo (`static` o `dynamic`), dedos extendidos/flexionados y relaciones geométricas.
3. Si no está validada para LSP, usa `status="pending_lsp_reference"`.
4. Agrega la imagen validada a `assets/signs/NOMBRE.png`.
5. Añade el nombre a la secuencia correspondiente (`LETTER_SEQUENCE`, `NUMBER_SEQUENCE` o `WORD_SEQUENCE`).

## Arquitectura

- `main.py`: ciclo de cámara, navegación y sesión del entrenador.
- `data/gestures.py`: plantillas editables de gestos LSP.
- `analysis/finger_analyzer.py`: análisis individual de pulgar, índice, medio, anular y meñique.
- `analysis/gesture_comparator.py`: puntuación de similitud, estados y sugerencias.
- `ui/`: interfaz dividida referencia/cámara y feedback.
- `utils/landmarks.py`: normalización de landmarks y vector de características para ML futuro.
- `tracking/gesture_buffer.py`: estabilidad temporal por mayoría de frames.
