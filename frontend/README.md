# Prepwise frontend

This Next.js App Router application uses TypeScript, Tailwind CSS, and Lucide React. For complete project setup and backend instructions, see the repository-level README.

## Local development

~~~powershell
Copy-Item .env.local.example .env.local -Force
npm install
npm run dev
~~~

Open http://localhost:3000. Configure the FastAPI base URL with NEXT_PUBLIC_API_BASE_URL in .env.local.
