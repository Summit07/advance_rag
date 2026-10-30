import './globals.css';

export const metadata = {
  title: 'Advance RAG Assistant',
  description: 'Intelligent Web Retrieval-Augmented Generation with Hybrid Search',
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-950 text-slate-100 antialiased">
        {children}
      </body>
    </html>
  );
}

