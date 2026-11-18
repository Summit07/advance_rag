/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  experimental: {
    agentUpgrade: "security",
  },
  async rewrites() {
    const backendUrl = process.env.BACKEND_URL || 'http://127.0.0.1:8000';
    return [  
      {
        source: '/api/backend/:path*',
        destination: `${backendUrl}/:path*`,
      },
      {
        source: '/backend/:path*',
        destination: `${backendUrl}/:path*`,
      },
      {
        source: '/api/:path*',
        destination: `${backendUrl}/api/:path*`,
      },
      {
        source: '/status',
        destination: `${backendUrl}/status`,
      },
      {
        source: '/index',
        destination: `${backendUrl}/index`,
      },
      {
        source: '/ask',
        destination: `${backendUrl}/ask`,
      },
    ];
  },
};

module.exports = nextConfig;
