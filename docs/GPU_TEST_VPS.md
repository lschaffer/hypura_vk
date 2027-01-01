# Recreating the RTX 5090 test VPS

The RTX 5090 results in the README were measured on a rented VPS (SimplePod:
RTX 5090 32 GB, 48 cores, 84 GB RAM, Ubuntu 24.04). It was deleted after
testing; everything needed to rebuild it is in this repo. Takes about 30–40
minutes, mostly model downloads.

1. Create a similar VPS: RTX 5090 or another CUDA GPU, Ubuntu 24.04,
   **at least 120 GB disk** (both models plus builds need about 105 GB).
2. Set it up:
   ```sh
   git clone https://github.com/lschaffer/hypura_vk && cd hypura_vk
   HYPURA_GPU_BACKEND=cuda bash scripts/linux_setup.sh
   ./target/release/hypura pull --models-dir /root/models qwen4
   ./target/release/hypura pull --models-dir /root/models mistral-5-nano:latest
   ./target/release/hypura serve --host 127.0.0.1 --port 6000 --context 131072 --models-dir /root/models
   ```
3. Connect from Windows: `.\scripts\pod_tunnel.ps1 -PodHost <new-ip> -SshPort 22`,
   then open `http://127.0.0.1:8600/dashboard`. Clients use
   `http://127.0.0.1:8600/v1`.

Keep Hypura bound to `127.0.0.1` and use the SSH tunnel: the server has no
authentication.
