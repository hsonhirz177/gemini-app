import express from "express";
import path from "path";
import dotenv from "dotenv";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI } from "@google/genai";

dotenv.config();

async function startServer() {
  const app = express();
  const PORT = 1967;

  app.use(express.json({ limit: "25mb" }));

  // Health check
  app.get("/api/health", (_req, res) => {
    res.json({ status: "ok" });
  });

  // Helper to initialize Gemini SDK safely
  function getGeminiAI() {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      throw new Error("GEMINI_API_KEY environment variable is missing.");
    }
    return new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build'
        }
      }
    });
  }

  // SSE Chat Stream Endpoint
  app.post("/api/chat/stream", async (req, res) => {
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");

    try {
      const {
        model = "gemini-3.6-flash",
        contents,
        useSearch = false,
        systemInstruction,
        thinkingLevel
      } = req.body;

      const ai = getGeminiAI();

      const config: any = {};

      if (systemInstruction) {
        config.systemInstruction = systemInstruction;
      }

      if (useSearch) {
        config.tools = [{ googleSearch: {} }];
      }

      if (thinkingLevel && model === "gemini-3.6-flash") {
        config.thinkingConfig = { thinkingLevel };
      }

      const responseStream = await ai.models.generateContentStream({
        model,
        contents,
        config
      });

      for await (const chunk of responseStream) {
        const text = chunk.text || "";
        const groundingChunks = chunk.candidates?.[0]?.groundingMetadata?.groundingChunks;
        
        const payload = {
          text,
          grounding: groundingChunks || null
        };

        res.write(`data: ${JSON.stringify(payload)}\n\n`);
      }

      res.write("data: [DONE]\n\n");
      res.end();
    } catch (error: any) {
      console.error("Chat streaming error:", error);
      res.write(`data: ${JSON.stringify({ error: error.message || "حدث خطأ أثناء معالجة الطلب" })}\n\n`);
      res.end();
    }
  });

  // Standard JSON Chat Endpoint (fallback)
  app.post("/api/chat", async (req, res) => {
    try {
      const {
        model = "gemini-3.6-flash",
        contents,
        useSearch = false,
        systemInstruction
      } = req.body;

      const ai = getGeminiAI();

      const config: any = {};
      if (systemInstruction) config.systemInstruction = systemInstruction;
      if (useSearch) config.tools = [{ googleSearch: {} }];

      const response = await ai.models.generateContent({
        model,
        contents,
        config
      });

      const groundingChunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks;

      res.json({
        text: response.text || "",
        grounding: groundingChunks || null
      });
    } catch (error: any) {
      console.error("Chat error:", error);
      res.status(500).json({ error: error.message || "فشل الاتصال بالذكاء الاصطناعي" });
    }
  });

  // Image Generation Endpoint
  app.post("/api/generate-image", async (req, res) => {
    try {
      const { prompt, aspectRatio = "1:1" } = req.body;

      if (!prompt) {
        return res.status(400).json({ error: "الرجاء توفير وصف للصورة" });
      }

      const ai = getGeminiAI();

      const response = await ai.models.generateContent({
        model: 'gemini-3.1-flash-lite-image',
        contents: {
          parts: [{ text: prompt }]
        },
        config: {
          imageConfig: {
            aspectRatio
          }
        }
      });

      let imageUrl: string | null = null;
      let textDescription = "";

      if (response.candidates?.[0]?.content?.parts) {
        for (const part of response.candidates[0].content.parts) {
          if (part.inlineData) {
            const base64Data = part.inlineData.data;
            const mimeType = part.inlineData.mimeType || "image/png";
            imageUrl = `data:${mimeType};base64,${base64Data}`;
          } else if (part.text) {
            textDescription += part.text;
          }
        }
      }

      if (!imageUrl) {
        return res.status(500).json({ error: "لم يقم النموذج بتوليد أي صورة" });
      }

      res.json({
        imageUrl,
        text: textDescription
      });
    } catch (error: any) {
      console.error("Image generation error:", error);
      res.status(500).json({ error: error.message || "حدث خطأ أثناء إنشاء الصورة" });
    }
  });

  // Vite Middleware setup for dev vs prod
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();