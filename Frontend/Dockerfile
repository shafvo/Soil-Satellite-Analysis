# ── Stage 1: Build React app ──────────────────────────────────────────────────
FROM node:18-alpine AS builder

WORKDIR /app

COPY Frontend/package*.json ./
RUN npm ci --prefer-offline

COPY Frontend/ .

# VITE_API_BASE_URL defaults to /api (proxied by Nginx), no override needed
RUN npm run build

# ── Stage 2: Serve with Nginx ─────────────────────────────────────────────────
FROM nginx:1.25-alpine

COPY --from=builder /app/dist          /usr/share/nginx/html
COPY Frontend/nginx.conf               /etc/nginx/conf.d/default.conf

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
