# 🤖 Mistral AI Chat Web Application

A modern, responsive web application that provides an interactive chat interface powered by Mistral AI. Built with Flask and featuring a beautiful, mobile-friendly UI.

## ✨ Features

- 🎨 **Modern UI**: Beautiful, responsive design with gradient backgrounds and smooth animations
- 💬 **Real-time Chat**: Interactive conversation with Mistral AI
- 📱 **Mobile Friendly**: Fully responsive design that works on all devices
- 💾 **Session Memory**: Remembers conversation history during your session
- 🧹 **Clear Chat**: Easy conversation clearing functionality
- 🔒 **Secure**: Built with security best practices
- 🐳 **Docker Ready**: Easy deployment with Docker and Docker Compose
- 🚀 **Production Ready**: Includes Nginx reverse proxy and SSL support

## 🛠️ Technology Stack

- **Backend**: Flask (Python)
- **AI Integration**: LangChain + Mistral AI
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Deployment**: Docker, Docker Compose, Nginx
- **Styling**: Custom CSS with modern design patterns

## 🚀 Quick Start

### Prerequisites

- Docker and Docker Compose installed
- Mistral AI API key

### 1. Clone and Setup

```bash
git clone <your-repo-url>
cd mistral-ai-chat
```

### 2. Configure Environment

```bash
cp env.example .env
# Edit .env file with your Mistral API key
```

### 3. Deploy

```bash
./deploy.sh
```

### 4. Access

Open your browser and go to: `http://localhost`

## 🔧 Manual Setup (Development)

### 1. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Set Environment Variables

```bash
export MISTRAL_API_KEY="your_api_key_here"
```

### 4. Run the Application

```bash
python app.py
```

The application will be available at: `http://localhost:5000`

## 📁 Project Structure

```
mistral-ai-chat/
├── app.py                 # Flask application
├── requirements.txt       # Python dependencies
├── Dockerfile            # Docker configuration
├── docker-compose.yml    # Docker Compose setup
├── nginx.conf           # Nginx configuration
├── deploy.sh            # Deployment script
├── env.example          # Environment variables template
├── README.md            # This file
├── templates/
│   └── index.html       # Main HTML template
└── static/              # Static assets (CSS, JS, images)
```

## 🔑 API Endpoints

- `GET /` - Main chat interface
- `POST /chat` - Send message to AI
- `GET /conversation` - Get conversation history
- `POST /clear` - Clear conversation
- `GET /health` - Health check endpoint

## 🐳 Docker Deployment

### Simple Deployment

```bash
# Build and run
docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

### Production Deployment

1. **SSL Certificates**: Place your SSL certificates in the `ssl/` directory
2. **Environment Variables**: Configure all necessary environment variables
3. **Domain Configuration**: Update `nginx.conf` with your domain name
4. **Security**: Review and update security headers in `nginx.conf`

## 🔒 Security Features

- HTTPS redirect
- Security headers (XSS, CSRF protection)
- Non-root Docker user
- Input validation and sanitization
- Rate limiting ready (can be added to Nginx)

## 🎨 UI Features

- **Gradient Backgrounds**: Modern purple-blue gradient design
- **Message Bubbles**: Chat-style message display
- **Typing Indicators**: Visual feedback during AI processing
- **Responsive Design**: Works on desktop, tablet, and mobile
- **Smooth Animations**: CSS transitions and hover effects
- **Error Handling**: User-friendly error messages

## 🔧 Configuration

### Environment Variables

- `MISTRAL_API_KEY`: Your Mistral AI API key (required)
- `FLASK_ENV`: Flask environment (development/production)
- `SECRET_KEY`: Flask secret key for sessions

### Customization

- **Styling**: Modify CSS in `templates/index.html`
- **Model**: Change Mistral model in `app.py` (line 12)
- **Port**: Update port in `docker-compose.yml` and `Dockerfile`

## 📊 Monitoring

- Health check endpoint: `/health`
- Docker health checks configured
- Logs available via `docker-compose logs`

## 🚨 Troubleshooting

### Common Issues

1. **API Key Error**: Ensure `MISTRAL_API_KEY` is set correctly
2. **Port Conflicts**: Change ports in `docker-compose.yml` if 80/5000 are in use
3. **SSL Issues**: For production, ensure SSL certificates are properly configured

### Debug Mode

```bash
# Run in debug mode
FLASK_ENV=development python app.py
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- Mistral AI for providing the AI capabilities
- LangChain for the AI integration framework
- Flask for the web framework
- All open-source contributors

---

**Made with ❤️ and powered by Mistral AI**
