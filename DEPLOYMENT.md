# 🚀 Deployment Guide - Mistral AI Chat

This guide provides step-by-step instructions for deploying your Mistral AI Chat application.

## 📋 Prerequisites

- Docker and Docker Compose installed
- Mistral AI API key
- Basic knowledge of command line

## 🎯 Deployment Options

### Option 1: Quick Local Deployment (Recommended for Testing)

```bash
# 1. Navigate to project directory
cd /home/azureuser/divakar_projects/dl_ai

# 2. Set up environment
cp env.example .env
# Edit .env file with your Mistral API key

# 3. Run the application
source venv/bin/activate
python app.py
```

**Access**: http://localhost:5000

### Option 2: Docker Deployment (Production Ready)

```bash
# 1. Navigate to project directory
cd /home/azureuser/divakar_projects/dl_ai

# 2. Set up environment
cp env.example .env
# Edit .env file with your Mistral API key

# 3. Deploy with script
./deploy.sh
```

**Access**: http://localhost (port 80)

### Option 3: Manual Docker Deployment

```bash
# 1. Build the image
docker build -t mistral-chat .

# 2. Run the container
docker run -d \
  --name mistral-chat \
  -p 5000:5000 \
  -e MISTRAL_API_KEY="your_api_key_here" \
  mistral-chat

# 3. Check status
docker ps
```

## 🔧 Configuration

### Environment Variables

Create a `.env` file with the following variables:

```bash
# Required
MISTRAL_API_KEY=your_mistral_api_key_here

# Optional
FLASK_ENV=production
SECRET_KEY=your_secret_key_here
```

### Getting Your Mistral API Key

1. Visit [Mistral AI Console](https://console.mistral.ai/)
2. Sign up or log in
3. Navigate to API Keys section
4. Create a new API key
5. Copy the key to your `.env` file

## 🌐 Production Deployment

### With Nginx (Recommended)

The included `docker-compose.yml` sets up:
- Flask application
- Nginx reverse proxy
- SSL termination (when certificates are provided)

```bash
# 1. Set up SSL certificates (optional)
mkdir ssl
# Place your cert.pem and key.pem files in ssl/ directory

# 2. Deploy
docker-compose up -d

# 3. Check status
docker-compose ps
```

### Cloud Deployment

#### AWS EC2

```bash
# 1. Launch EC2 instance (Ubuntu 20.04+)
# 2. Install Docker
sudo apt update
sudo apt install docker.io docker-compose

# 3. Clone your repository
git clone <your-repo-url>
cd mistral-ai-chat

# 4. Configure and deploy
cp env.example .env
# Edit .env with your API key
./deploy.sh
```

#### Google Cloud Platform

```bash
# 1. Create Compute Engine instance
# 2. Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# 3. Deploy application
git clone <your-repo-url>
cd mistral-ai-chat
cp env.example .env
# Configure .env
./deploy.sh
```

#### DigitalOcean Droplet

```bash
# 1. Create Ubuntu droplet
# 2. Install Docker
sudo apt update
sudo apt install docker.io docker-compose

# 3. Deploy
git clone <your-repo-url>
cd mistral-ai-chat
cp env.example .env
# Configure .env
./deploy.sh
```

## 🔍 Monitoring and Maintenance

### Health Checks

```bash
# Check application health
curl http://localhost/health

# Check Docker containers
docker-compose ps

# View logs
docker-compose logs -f
```

### Updating the Application

```bash
# 1. Pull latest changes
git pull

# 2. Rebuild and restart
docker-compose down
docker-compose build
docker-compose up -d
```

### Backup

```bash
# Backup configuration
cp .env .env.backup
cp docker-compose.yml docker-compose.yml.backup
```

## 🚨 Troubleshooting

### Common Issues

1. **Port Already in Use**
   ```bash
   # Change ports in docker-compose.yml
   ports:
     - "8080:5000"  # Use port 8080 instead of 80
   ```

2. **API Key Issues**
   ```bash
   # Verify API key in .env file
   cat .env
   
   # Test API key
   curl -H "Authorization: Bearer YOUR_API_KEY" \
        https://api.mistral.ai/v1/models
   ```

3. **Docker Issues**
   ```bash
   # Restart Docker service
   sudo systemctl restart docker
   
   # Clean up containers
   docker-compose down
   docker system prune -f
   ```

4. **Memory Issues**
   ```bash
   # Check system resources
   free -h
   df -h
   
   # Increase swap if needed
   sudo fallocate -l 2G /swapfile
   sudo chmod 600 /swapfile
   sudo mkswap /swapfile
   sudo swapon /swapfile
   ```

### Logs and Debugging

```bash
# Application logs
docker-compose logs mistral-chat

# Nginx logs
docker-compose logs nginx

# System logs
journalctl -u docker
```

## 🔒 Security Considerations

1. **API Key Security**
   - Never commit API keys to version control
   - Use environment variables
   - Rotate keys regularly

2. **Network Security**
   - Use HTTPS in production
   - Configure firewall rules
   - Limit access to necessary ports

3. **Container Security**
   - Keep base images updated
   - Run containers as non-root user
   - Use minimal base images

## 📊 Performance Optimization

1. **Resource Limits**
   ```yaml
   # In docker-compose.yml
   services:
     mistral-chat:
       deploy:
         resources:
           limits:
             memory: 512M
             cpus: '0.5'
   ```

2. **Caching**
   - Enable browser caching for static assets
   - Use Redis for session storage (optional)

3. **Load Balancing**
   - Use multiple worker processes
   - Configure Nginx load balancing

## 🎉 Success!

Once deployed, your Mistral AI Chat application will be available at:
- **Local**: http://localhost:5000
- **Production**: http://your-domain.com

The application includes:
- ✅ Modern, responsive UI
- ✅ Real-time chat functionality
- ✅ Session management
- ✅ Error handling
- ✅ Health monitoring
- ✅ Production-ready configuration

## 📞 Support

If you encounter issues:
1. Check the logs: `docker-compose logs -f`
2. Verify configuration: `cat .env`
3. Test API connectivity
4. Review this deployment guide

---

**Happy Chatting! 🤖💬**
