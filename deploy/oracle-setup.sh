#!/bin/sh
# Run ON the Oracle VM (Ubuntu, Always Free Ampere A1) after you ssh in:  sh oracle-setup.sh
# Installs Docker, opens ports 80/443 in the VM firewall, clones the repo and prepares .env. Secrets are typed by YOU.
set -eu
sudo apt-get update -y && sudo apt-get install -y docker.io docker-compose-v2 git curl
sudo usermod -aG docker "$USER"
# Oracle Ubuntu images ship with restrictive iptables rules: open web ports (also open them in the VCN security list!)
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo sh -c 'netfilter-persistent save 2>/dev/null || iptables-save > /etc/iptables/rules.v4' || true
[ -d apexflow ] || git clone --branch claude/advisor-opus-be087c https://github.com/Siddharthhhhhhokay/RAG-LangChain-AI-System.git apexflow
cd apexflow
IP=$(curl -fsS https://api.ipify.org)
HOST=$(echo "$IP" | tr . -).sslip.io      # free hostname that resolves to the VM, no account or domain to buy
if [ ! -f .env ]; then
  cp .env.example .env
  printf '\nAPEXFLOW_HOST=%s\nCOOKIE_SECURE=true\nTRUSTED_PROXY_HOPS=1\nAPP_BIND=127.0.0.1\n' "$HOST" >> .env
  echo "Created .env. Now edit it (nano .env) and fill JWT_SECRET, SEED_USERS, GROQ_API_KEY, GEMINI_API_KEY, METRICS_TOKEN."
fi
echo "Then log out and in again (docker group), and run:  cd apexflow && docker compose --profile https up -d --build"
echo "The site will be at https://$HOST  (first build takes a while; the first HTTPS certificate takes ~1 minute)"
