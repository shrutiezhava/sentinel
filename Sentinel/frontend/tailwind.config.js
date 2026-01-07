/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        glass: "rgba(255,255,255,0.08)"
      },
      boxShadow: {
        glass: "0 8px 32px rgba(0,0,0,0.45)"
      }
    }
  },
  plugins: []
}

