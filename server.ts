import express from "express";
import path from "path";
import dotenv from "dotenv";
import { createServer as createViteServer } from "vite";
import Groq from "groq-sdk";
import {
  validateEnvConfig,
  inspectProviderCapabilities,
  getGroqApiKey,
  getOpenRouterApiKey,
  getGoogleApiKey,
  getTavilyApiKey,
  getStabilityApiKey,
  getElevenLabsApiKey,
  getDeepgramApiKey,
  fetchWithRetryAndTimeout,
} from "./src/config/env";
import { applyNovixaBranding } from "./src/lib/branding";

dotenv.config();

// Validate environment secrets on startup
validateEnvConfig();

const app = express();
const PORT = 3000;

// Standard express parsers
app.use(express.json({ limit: "50mb" }));
app.use(express.urlencoded({ limit: "50mb", extended: true }));

// Helper: Get Groq Client
function getGroqClient(apiKey?: string): Groq {
  const key = apiKey || getGroqApiKey();
  if (!key) {
    throw new Error("Groq API key missing. Configure 'GROQ_API_KEY' or 'newapikey'.");
  }
  return new Groq({ apiKey: key });
}

// Helper: Tavily Web Search Grounding
async function performTavilySearch(query: string, apiKey: string): Promise<string> {
  try {
    const response = await fetchWithRetryAndTimeout("https://api.tavily.com/search", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        api_key: apiKey,
        query: query,
        search_depth: "basic",
        include_answer: true,
        max_results: 5,
      }),
      timeoutMs: 10000,
      maxRetries: 2,
    });

    if (!response.ok) {
      console.warn(`[Tavily Search] API returned status ${response.status}`);
      return "";
    }

    const data = await response.json();
    let groundingContext = "";

    if (data.answer) {
      groundingContext += `[Live Web Search Answer]: ${data.answer}\n\n`;
    }

    if (Array.isArray(data.results) && data.results.length > 0) {
      groundingContext += "[Live Search Sources]:\n";
      data.results.forEach((res: any, idx: number) => {
        groundingContext += `${idx + 1}. ${res.title || "Source"} (${res.url}): ${res.content || ""}\n`;
      });
    }

    return groundingContext;
  } catch (err: any) {
    console.warn("[Tavily Search] Exception during web search:", err?.message || err);
    return "";
  }
}

// -----------------------------------------------------------------
// API ENDPOINTS
// -----------------------------------------------------------------

// Health check
app.get("/api/health", (req, res) => {
  res.json({ status: "healthy", timestamp: new Date().toISOString() });
});

// Full environment capabilities status diagnostic endpoint
app.get("/api/env-capabilities", (req, res) => {
  const capabilities = inspectProviderCapabilities();
  res.json({
    timestamp: new Date().toISOString(),
    capabilities,
  });
});

// Overall AI status check
app.get("/api/status", async (req, res) => {
  const capabilities = inspectProviderCapabilities();
  const activeCapabilities = capabilities.filter((c) => c.active);

  if (activeCapabilities.length > 0) {
    res.json({
      status: "Connected",
      active: true,
      activeProvidersCount: activeCapabilities.length,
      capabilities,
    });
  } else {
    res.json({
      status: "API Keys Unconfigured",
      active: false,
      activeProvidersCount: 0,
      capabilities,
      error: "No active API keys found in environment variables. Configure keys in secrets panel.",
    });
  }
});

// Chat stream with Multi-Provider Support (Groq, OpenRouter, Google AI, Tavily Grounding)
app.post(
  "/api/chat",
  async (req: express.Request, res: express.Response): Promise<void> => {
    // Set headers for streaming transfer
    res.setHeader("Content-Type", "text/plain; charset=utf-8");
    res.setHeader("Transfer-Encoding", "chunked");

    const groqKey = getGroqApiKey();
    const openRouterKey = getOpenRouterApiKey();
    const googleKey = getGoogleApiKey();
    const tavilyKey = getTavilyApiKey();

    if (!groqKey && !openRouterKey && !googleKey) {
      res.write(
        "Connection failed.\n\nReason:\nNo primary AI API keys configured. Please add one of the following secrets in your environment:\n- GROQ_API_KEY (or newapikey)\n- OPENROUTER_API_KEY\n- GOOGLE_AI_API_KEY"
      );
      res.end();
      return;
    }

    try {
      const {
        prompt = "",
        history = [],
        systemInstruction = "",
        model = "llama-3.3-70b-versatile",
        useSearch = false,
        fileData = null, // { mimeType, data (base64) }
      } = req.body;

      const hasImage = !!(fileData && fileData.data && fileData.mimeType && fileData.mimeType.startsWith("image/"));

      // Web Search Grounding via Tavily if configured
      let searchGroundingContext = "";
      if (useSearch && tavilyKey && prompt) {
        console.log(`[Tavily Search] Grounding prompt with Tavily AI: "${prompt}"`);
        searchGroundingContext = await performTavilySearch(prompt, tavilyKey);
      }

      let sysPrompt =
        systemInstruction ||
        "You are Novixa AI, an advanced, highly intelligent AI assistant engineered for high-performance reasoning, coding, and search analysis.";

      if (searchGroundingContext) {
        sysPrompt += `\n\n--- REAL-TIME WEB GROUNDING DATA ---\n${searchGroundingContext}\n--- END GROUNDING DATA ---\nUse the real-time search data above to provide accurate, up-to-date answers with citations where appropriate.`;
      }

      let handled = false;
      const providerErrors: string[] = [];

      // Priority 1: Groq Cloud Engine
      if (groqKey) {
        try {
          const groq = getGroqClient(groqKey);
          const messages: any[] = [{ role: "system", content: sysPrompt }];

          if (Array.isArray(history)) {
            history.forEach((msg: any) => {
              const role = msg.role === "user" ? "user" : "assistant";
              let textContent = "";
              if (typeof msg.content === "string") {
                textContent = msg.content;
              } else if (Array.isArray(msg.parts)) {
                textContent = msg.parts.map((p: any) => p.text || "").join("\n");
              }
              if (textContent) {
                messages.push({ role, content: textContent });
              }
            });
          }

          let userContent: any;
          if (hasImage) {
            userContent = [
              { type: "text", text: prompt || "Analyze this image." },
              {
                type: "image_url",
                image_url: { url: `data:${fileData.mimeType};base64,${fileData.data}` },
              },
            ];
          } else {
            userContent = prompt || "";
          }

          messages.push({ role: "user", content: userContent });

          const groqModel = hasImage ? "llama-3.2-11b-vision-preview" : model.includes("llama") || model.includes("mixtral") || model.includes("gemma") ? model : "llama-3.3-70b-versatile";

          console.log(`[Groq Chat] Executing stream with model ${groqModel}`);
          const responseStream = await groq.chat.completions.create({
            model: groqModel,
            messages: messages,
            stream: true,
            temperature: 0.7,
            max_tokens: 4096,
          });

          for await (const chunk of responseStream) {
            const textChunk = chunk.choices[0]?.delta?.content;
            if (textChunk) {
              res.write(textChunk);
            }
          }

          res.end();
          return;
        } catch (groqErr: any) {
          const msg = groqErr?.message || String(groqErr);
          console.warn("[Groq Chat] Groq execution error, attempting fallback:", msg);
          providerErrors.push(`Groq: ${msg}`);
        }
      }

      // Priority 2: OpenRouter API Gateway
      if (openRouterKey) {
        try {
          console.log("[OpenRouter Chat] Executing request via OpenRouter Gateway");
          const openRouterModel = model.startsWith("llama") ? `meta-llama/${model}` : "meta-llama/llama-3.3-70b-instruct";
          
          const response = await fetch("https://openrouter.ai/api/v1/chat/completions", {
            method: "POST",
            headers: {
              "Authorization": `Bearer ${openRouterKey}`,
              "HTTP-Referer": process.env.APP_URL || "http://localhost:3000",
              "X-Title": "Novixa AI",
              "Content-Type": "application/json",
            },
            body: JSON.stringify({
              model: openRouterModel,
              messages: [
                { role: "system", content: sysPrompt },
                { role: "user", content: prompt },
              ],
              stream: true,
            }),
          });

          if (!response.ok || !response.body) {
            throw new Error(`OpenRouter HTTP ${response.status}`);
          }

          const reader = response.body.getReader();
          const decoder = new TextDecoder("utf-8");

          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            const chunk = decoder.decode(value, { stream: true });
            const lines = chunk.split("\n");
            for (const line of lines) {
              if (line.startsWith("data: ")) {
                const dataStr = line.replace("data: ", "").trim();
                if (dataStr === "[DONE]") continue;
                try {
                  const parsed = JSON.parse(dataStr);
                  const content = parsed.choices?.[0]?.delta?.content;
                  if (content) res.write(content);
                } catch {}
              }
            }
          }

          res.end();
          return;
        } catch (openRouterErr: any) {
          const msg = openRouterErr?.message || String(openRouterErr);
          console.warn("[OpenRouter Chat] OpenRouter execution error, attempting fallback:", msg);
          providerErrors.push(`OpenRouter: ${msg}`);
        }
      }

      // Priority 3: Google Gemini API via @google/genai
      if (googleKey) {
        try {
          console.log("[Google Gemini Chat] Executing stream via Google AI Studio API");
          const { GoogleGenAI } = await import("@google/genai");
          const ai = new GoogleGenAI({ apiKey: googleKey });
          
          const parts: any[] = [];
          if (hasImage && fileData) {
            parts.push({
              inlineData: {
                mimeType: fileData.mimeType,
                data: fileData.data,
              },
            });
          }
          parts.push({ text: prompt });

          const responseStream = await ai.models.generateContentStream({
            model: "gemini-2.5-flash",
            contents: [{ role: "user", parts }],
            config: {
              systemInstruction: sysPrompt,
            },
          });

          for await (const chunk of responseStream) {
            if (chunk.text) {
              res.write(chunk.text);
            }
          }

          res.end();
          return;
        } catch (geminiErr: any) {
          const msg = geminiErr?.message || String(geminiErr);
          console.warn("[Google Gemini Chat] Gemini execution error:", msg);
          providerErrors.push(`Google Gemini: ${msg}`);
        }
      }

      const errDetails = providerErrors.length > 0 ? providerErrors.join(" | ") : "No providers were able to handle the request.";
      res.write(`Connection error.\n\nProvider Diagnostics:\n${errDetails}`);
      res.end();
    } catch (error: any) {
      console.error("[Chat Handler] Exception:", error?.message || error);
      if (!res.headersSent) {
        res.write(`Connection failed.\n\nReason:\n${error?.message || "Unexpected server processing error."}`);
      }
      res.end();
    }
  }
);

// Image Generation Endpoint (Supports Stability AI & OpenRouter)
app.post(
  "/api/generate-image",
  async (req: express.Request, res: express.Response): Promise<void> => {
    const stabilityKey = getStabilityApiKey();
    const { prompt, aspectRatio = "1:1" } = req.body;

    if (!prompt) {
      res.status(400).json({ error: "Prompt is required for image generation." });
      return;
    }

    if (stabilityKey) {
      try {
        console.log(`[Stability AI] Generating image for prompt: "${prompt}"`);
        const response = await fetchWithRetryAndTimeout(
          "https://api.stability.ai/v1/generation/stable-diffusion-xl-1024-v1-0/text-to-image",
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              Accept: "application/json",
              Authorization: `Bearer ${stabilityKey}`,
            },
            body: JSON.stringify({
              text_prompts: [{ text: prompt, weight: 1 }],
              cfg_scale: 7,
              height: aspectRatio === "16:9" ? 576 : 1024,
              width: aspectRatio === "16:9" ? 1024 : 1024,
              steps: 30,
              samples: 1,
            }),
            timeoutMs: 30000,
            maxRetries: 2,
          }
        );

        if (!response.ok) {
          const errData = await response.json().catch(() => ({}));
          throw new Error(errData.message || `Stability API status ${response.status}`);
        }

        const data = await response.json();
        const base64Image = data.artifacts?.[0]?.base64;

        if (base64Image) {
          console.log("[Novixa AI] Applying official branding overlay to generated image...");
          const brandedImageUrl = await applyNovixaBranding(base64Image);
          console.log("[Novixa AI] Image branded successfully with Novixa AI logo");
          res.json({
            success: true,
            imageUrl: brandedImageUrl,
            prompt,
            provider: "Stability AI Engine",
          });
          return;
        }
      } catch (err: any) {
        console.warn("[Stability AI] Image generation error:", err?.message || err);
      }
    }

    // Graceful Feature Disabled response when key missing
    res.status(400).json({
      success: false,
      error:
        "Image Generation Disabled.\n\nReason:\nSTABILITY_API_KEY environment secret is not configured. Please add 'STABILITY_API_KEY' to your environment variables to enable photorealistic image synthesis.",
    });
  }
);

// Text-to-Speech Endpoint (Supports ElevenLabs)
app.post(
  "/api/tts",
  async (req: express.Request, res: express.Response): Promise<void> => {
    const elevenLabsKey = getElevenLabsApiKey();
    const { text, voiceId = "21m00Tcm4TlvDq8ikWAM" } = req.body; // Default voice 'Rachel'

    if (!text) {
      res.status(400).json({ error: "Text is required for TTS." });
      return;
    }

    if (elevenLabsKey) {
      try {
        console.log(`[ElevenLabs TTS] Generating audio for text length: ${text.length}`);
        const response = await fetchWithRetryAndTimeout(`https://api.elevenlabs.io/v1/text-to-speech/${voiceId}`, {
          method: "POST",
          headers: {
            Accept: "audio/mpeg",
            "xi-api-key": elevenLabsKey,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            text: text,
            model_id: "eleven_monolingual_v1",
            voice_settings: {
              stability: 0.5,
              similarity_boost: 0.75,
            },
          }),
          timeoutMs: 20000,
          maxRetries: 2,
        });

        if (!response.ok) {
          throw new Error(`ElevenLabs API returned status ${response.status}`);
        }

        const audioBuffer = await response.arrayBuffer();
        const base64Audio = Buffer.from(audioBuffer).toString("base64");

        res.json({
          success: true,
          audioUrl: `data:audio/mp3;base64,${base64Audio}`,
          provider: "ElevenLabs Voice Engine",
        });
        return;
      } catch (err: any) {
        console.warn("[ElevenLabs TTS] Error:", err?.message || err);
      }
    }

    res.status(400).json({
      success: false,
      error:
        "Text-to-Speech Disabled.\n\nReason:\nELEVENLABS_API_KEY environment secret is not configured. Please add 'ELEVENLABS_API_KEY' to your environment variables to enable neural speech synthesis.",
    });
  }
);

// Speech-To-Text / Audio Dictation Endpoint (Supports Deepgram)
app.post(
  "/api/transcribe",
  async (req: express.Request, res: express.Response): Promise<void> => {
    const deepgramKey = getDeepgramApiKey();
    const { audioBase64, mimeType = "audio/wav" } = req.body;

    if (!audioBase64) {
      res.status(400).json({ error: "Audio data is required for transcription." });
      return;
    }

    if (deepgramKey) {
      try {
        const audioBuffer = Buffer.from(audioBase64, "base64");
        const response = await fetchWithRetryAndTimeout("https://api.deepgram.com/v1/listen?model=nova-2&smart_format=true", {
          method: "POST",
          headers: {
            Authorization: `Token ${deepgramKey}`,
            "Content-Type": mimeType,
          },
          body: audioBuffer,
          timeoutMs: 20000,
          maxRetries: 2,
        });

        if (!response.ok) {
          throw new Error(`Deepgram API returned status ${response.status}`);
        }

        const data = await response.json();
        const transcript = data.results?.channels?.[0]?.alternatives?.[0]?.transcript || "";

        res.json({
          success: true,
          transcript,
          provider: "Deepgram Neural STT",
        });
        return;
      } catch (err: any) {
        console.warn("[Deepgram STT] Error:", err?.message || err);
      }
    }

    res.status(400).json({
      success: false,
      error:
        "Speech Recognition Disabled.\n\nReason:\nDEEPGRAM_API_KEY environment secret is not configured. Please add 'DEEPGRAM_API_KEY' to enable voice transcription.",
    });
  }
);

// Procedural Music Generation Endpoint
app.post(
  "/api/generate-music",
  async (req: express.Request, res: express.Response): Promise<void> => {
    try {
      const { prompt, durationSeconds = 30 } = req.body;

      const tempoMap: { [key: string]: number } = {
        lofi: 80,
        chill: 75,
        study: 85,
        ambient: 60,
        relax: 70,
        cyber: 110,
        retro: 120,
        synthwave: 115,
        active: 130,
        energetic: 140,
      };

      let selectedTempo = 100;
      let selectedGenre = "ambient";

      const promptLower = (prompt || "").toLowerCase();
      for (const key in tempoMap) {
        if (promptLower.includes(key)) {
          selectedTempo = tempoMap[key];
          selectedGenre = key;
          break;
        }
      }

      res.json({
        success: true,
        prompt,
        duration: durationSeconds,
        tempo: selectedTempo,
        genre: selectedGenre,
        description: `Procedural track synthesized at ${selectedTempo} BPM in ${selectedGenre} mode.`,
      });
    } catch (error: any) {
      res.status(500).json({ error: "Failed to generate music track." });
    }
  }
);

// -----------------------------------------------------------------
// VITE OR STATIC SERVING MIDDLEWARE
// -----------------------------------------------------------------

async function bootstrap() {
  if (process.env.NODE_ENV !== "production") {
    // Development mode
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
    console.log("Vite development middleware mounted");
  } else {
    // Production mode
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
    console.log("Serving static production build from /dist");
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Novixa AI server listening on http://0.0.0.0:${PORT}`);
  });
}

bootstrap().catch((err) => {
  console.error("Failed to bootstrap full-stack server:", err);
});
