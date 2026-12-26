/**
 * MetS Predictor API Server
 */

const express = require('express');
const cors = require('cors');

// Server Setup & Configuration   
const { config, connectDB, validateConfig } = require('./config/config');
const { notFoundHandler, errorHandler } = require('./middlewares/middleware');

// Routes
const authRoutes = require('./routes/auth');
const metsRoutes = require('./routes/mets');
const newsRoutes = require('./routes/news');
const chatRoutes = require('./routes/chat');

// Controllers
const { checkHealth } = require('./controllers/metsController');

// Services
const { loadRecommendations } = require('./services/recommendationsService');

// Jobs
const { startNewsSyncJob } = require('./jobs/newsSync');

// ==================== App Setup ====================

const app = express();

app.use(cors({ origin: config.corsOrigins, credentials: true }));
app.use(express.json({ limit: '10mb' }));

if (config.isDev) {
    app.use((req, _res, next) => {
        console.log(`${new Date().toISOString()} | ${req.method} ${req.path}`);
        next();
    });
}

// ==================== Routes ====================

// API Routing: /api/...
app.get('/api/health',checkHealth);
app.use('/api/auth', authRoutes);
app.use('/api/mets', metsRoutes);
app.use('/api/news', newsRoutes);
app.use('/api/chat', chatRoutes);

// Error handling middleware Routes
app.use(notFoundHandler);
app.use(errorHandler);

// ==================== Startup ====================

const startServer = async () => {
    try {

        validateConfig();

         // Load recommendations
        loadRecommendations();

        await connectDB();

        const server = app.listen(config.port, () => {
            console.log('Server is running on port:', config.port);
            console.log(`http://localhost:${config.port}`);
            console.log(`Environment:${config.nodeEnv}`);
            console.log(`Prediction Service: ${config.pythonServiceUrl}`);
        });

        // Start the news sync job
        const newsJob = startNewsSyncJob();

        // Shutdown handling
        const gracefulShutdown = () => {
            console.log('Shutting down gracefully...');
            newsJob.stop();
            server.close(() => {
                console.log('Server closed.');
                process.exit(0);
            });
            setTimeout(() => {
                console.error('Forcing shutdown after 10 seconds.');
                process.exit(1);
            }, 10000);
        };

        process.on('SIGINT', gracefulShutdown);
        process.on('SIGTERM', gracefulShutdown);

    } catch (error) {
        console.error('❌ Failed to start server:', error.message);
        process.exit(1);
    }
};



// ==================== Process Errors ====================

process.on('unhandledRejection', (reason) => {
    console.error('❌ Unhandled Rejection:', reason);
});

process.on('uncaughtException', (error) => {
    console.error('❌ Uncaught Exception:', error);
    process.exit(1);
});


if (require.main === module) {
    startServer();
}

module.exports = app;
