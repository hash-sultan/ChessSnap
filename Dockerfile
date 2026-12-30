# ChessSnap web app for Render (render.yaml) or any Docker host.
# Build: docker build -t chesssnap .          Run: docker run -p 7860:7860 chesssnap   -> http://localhost:7860
# The image runs the app as it is locally: YOLO corner model + YOLO26n piece detector on onnxruntime (no PyTorch),
# chess-rule decoding, and Debian's Stockfish (found at /usr/games/stockfish by chesssnap.engine).
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends stockfish curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY deploy/requirements.txt requirements.txt
# extra_ca: optional build secret for building behind an HTTPS-scanning proxy or antivirus, e.g.
#   docker build --secret id=extra_ca,src=proxy_root.pem ...   (Render builds without it)
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then export PIP_CERT=/run/secrets/extra_ca; fi; \
    pip install --no-cache-dir -r requirements.txt

# The two models are not in git: they are attached to a GitHub Release and checked against these hashes.
ARG MODELS_URL=https://github.com/hash-sultan/ChessSnap/releases/download/models-v1
RUN mkdir checkpoints \
 && curl -fsSL -o checkpoints/corners_yolo.onnx "$MODELS_URL/corners_yolo.onnx" \
 && curl -fsSL -o checkpoints/pieces_yolo.onnx "$MODELS_URL/pieces_yolo.onnx" \
 && printf '%s\n' \
    "a660683a85c666b3eab2b3762ef2b5297baf7eb78cbf1544c60c902bb8270e94  checkpoints/corners_yolo.onnx" \
    "faef186414c74b0a7a90395f68909d294b5c314b27615fc70ccf49172263d1fd  checkpoints/pieces_yolo.onnx" \
    | sha256sum -c -

COPY chesssnap chesssnap
COPY app app

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# 0.0.0.0 so the host can reach it; one onnxruntime thread per model suits a fractional CPU (chesssnap.corners)
ENV GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_ANALYTICS_ENABLED=False \
    CHESSSNAP_ORT_THREADS=1 \
    PYTHONUNBUFFERED=1
EXPOSE 7860
# Render passes the port to listen on in $PORT
CMD ["sh", "-c", "GRADIO_SERVER_PORT=${PORT:-7860} exec python app/app.py"]
