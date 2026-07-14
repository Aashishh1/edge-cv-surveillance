# Edge deployment

Install the base operating-system camera drivers, clone the project, create a virtual environment, and install `pip install -r requirements-edge.txt`. On Jetson, install NVIDIA's matching ONNX Runtime/TensorRT packages from the JetPack release; on Raspberry Pi with Coral, install the Coral runtime and the appropriate accelerator delegate. Start with an ONNX model and run `python -m src.pipeline --source 0 --save-output`.

Enable automatic startup with `sudo cp deploy/surveillance.service /etc/systemd/system/`, then run `sudo systemctl daemon-reload && sudo systemctl enable --now surveillance`.

If the camera cannot open, add the service user to the `video` group and verify `/dev/video0` permissions. If FPS falls over time, monitor temperature, add cooling, reduce input resolution, and use a lower-rate camera source.
