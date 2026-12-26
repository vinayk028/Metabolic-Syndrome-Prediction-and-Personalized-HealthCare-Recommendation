const cron = require('node-cron');
const { config } = require('../config/config');
const newsService = require('../services/newsService');


const syncNews = async () => {
    try 
    {
        const result = await newsService.fetchAndStoreNews();
        console.log('News Sync:', result.message);
    } catch (error) 
    {
        console.error('News Sync error:', error.message);
    }
};


const startNewsSyncJob = () => {
    // Initial fetch on startup
    syncNews();
    return cron.schedule(`*/${config.newsRefreshMinutes} * * * *`, syncNews);
};

module.exports = { startNewsSyncJob };