# Deploying the public demo on Oracle Cloud Always Free

Free only. Hugging Face was the first choice; sign-up was not possible for the user, so this is the fallback decided on 2026-12-14.
**You do the sign-up and the secrets; nothing here is done on your behalf.** Always Free limits change: check them in the
console before you rely on them (InfoQ reported the Ampere A1 allowance cut to 2 OCPU / 12 GB in June 2026, unconfirmed by Oracle).

1. **Sign up** at cloud.oracle.com (free tier; identity and card check, no charge while you stay on Always Free resources).
   Choose a home region with Ampere A1 capacity (capacity is sometimes "out of host capacity": retry later or another availability domain).
2. **Create the VM:** Compute > Instances > Create. Image Ubuntu 24.04 (aarch64), shape `VM.Standard.A1.Flex` with 2 OCPU / 12 GB
   (stay inside the Always Free allowance shown in the console; the shape page labels "Always Free-eligible"). Add your SSH public key. Boot volume 50 GB.
3. **Open ports 80 and 443** in the VCN: Networking > Virtual Cloud Networks > your VCN > Security List > Add Ingress Rules,
   source `0.0.0.0/0`, TCP, destination ports 80 and 443. (Do not open 7860: the app listens on loopback only.)
4. **On the VM:** `ssh ubuntu@<public-ip>`, then fetch and run the setup script:
   `curl -fsSLO https://raw.githubusercontent.com/Siddharthhhhhhokay/RAG-LangChain-AI-System/claude/advisor-opus-be087c/deploy/oracle-setup.sh && sh oracle-setup.sh`
5. **Fill the secrets yourself** in `apexflow/.env`: `JWT_SECRET` (`openssl rand -base64 48`), `SEED_USERS` (copy the line from
   `~/.apexflow-demo-users.env` on your Mac), `GROQ_API_KEY`, `GEMINI_API_KEY`, `METRICS_TOKEN`. The file is not in git.
6. **Start it:** log out/in, then `cd apexflow && docker compose --profile https up -d --build`. The first build takes a while
   (CPU torch, baked models). The site comes up at `https://<ip-with-dashes>.sslip.io` with an automatic certificate.
7. **Check:** sign in as the admin account, open `/api/admin/client-ip` (it must show YOUR address, not 172.x), and `/metrics`
   with the bearer token. Then tell Claude the URL and it will run the end-to-end check (one real question through Groq).

Notes: the Ollama/3B Private mode is NOT enabled on this VM (no local model on a 2 OCPU host: 158 s per answer measured).
Accounts survive restarts here (named volumes), unlike the Space. Stop the VM from the console when you no longer want it.
