FROM python:3.12-slim
WORKDIR /lab
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libegl1 libegl-mesa0 libglfw3 git procps && rm -rf /var/lib/apt/lists/*
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock
COPY . .
RUN pip install --no-deps -e .
ENV MUJOCO_GL=egl
CMD ["axiom", "dashboard"]
