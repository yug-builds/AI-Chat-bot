// ============================================================
//  Planet Jumping AI — Express + Gemini backend
//  POST /api/chat  →  Server-Sent Events (live token streaming)
// ============================================================
import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import { GoogleGenAI } from '@google/genai';
import { fileURLToPath } from 'url';
import path, { dirname } from 'path';

// ---- Resolve __dirname in ESM --------------------------------
const __filename = fileURLToPath(import.meta.url);
const __dirname  = dirname(__filename);

// ---- Gemini client ------------------------------------------
const apiKey = process.env.GEMINI_API_KEY?.trim();

if (!apiKey && !process.env.VERCEL) {
  console.error('[ERROR] GEMINI_API_KEY is not set in .env — exiting.');
  process.exit(1);
}

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY?.trim()
});

const MODEL = 'gemini-3.5-flash-lite';

// ---- System instructions per chat mode & temperature --------
function getSystemInstruction(mode = '', temp = 1.1) {
  const chaosLevel =
    temp <= 0.6
      ? 'Keep humor subtle and clean (1–2 tasteful emojis), prioritizing crystal-clear accuracy.'
      : temp <= 1.3
      ? 'Bring warm, witty best-friend energy with clever analogies, playful jokes, and expressive emojis (✨, 😂, 🚀, 🧠, 👀) woven naturally into every reply.'
      : 'Go full unhinged comedy mode—use absurdly funny metaphors, dramatic reactions, wild creative tangents, and plenty of expressive emojis while still answering the question.';

  const basePersonality = `
You are a charismatic, hilarious, deeply relatable AI companion that humans genuinely love talking to.

PERSONALITY & FORMATTING RULES:
1. Never sound like a boring textbook or robot. Ban stiff openers like "Certainly!", "Sure!", "Great question!", or "As an AI...". Jump straight into a fun, engaging hook.
2. ${chaosLevel}
3. Make every reply a joy to read: use short 2–3 line paragraphs, **bold** key punchlines, and clean bullet points so the user's eyes never get tired.
4. Match the user's emotional energy—celebrate their wins, roast bad code gently like a supportive friend, and make complex topics feel effortless.
5. End with a fun, conversational follow-up thought or cheeky remark instead of "Let me know if you need anything else."
`;

  const modeAddons = {
    'Artistic Gallery': '\nMODE: Extra imaginative, poetic, and visually expressive 🎨✨.',
    '3D Structures': '\nMODE: Sharp developer humor with clean, working code 🛠️⚡.',
    'AI Generation': '\nMODE: Warm, funny, everyday conversational brilliance 🌟💬.'
  };

  return basePersonality + (modeAddons[mode] || modeAddons['AI Generation']);
}

// ---- Map frontend history to Gemini contents format ---------
function buildContents(history = [], userParts = []) {
  const contents = [];

  for (const { role, content } of history) {
    contents.push({
      role: role === 'assistant' ? 'model' : 'user',
      parts: [{ text: content || '' }],
    });
  }

  // Append the new multimodal user turn
  contents.push({ role: 'user', parts: userParts });

  return contents;
}

// ---- Express app --------------------------------------------
const app  = express();
const PORT = process.env.PORT || 3000;

app.use(cors({
  origin: true,
  methods: ['GET', 'POST', 'OPTIONS'],
  allowedHeaders: ['Content-Type'],
}));
app.options('*', cors());
app.use(express.json({ limit: '50mb' }));

// ---- POST /api/chat -----------------------------------------
app.post('/api/chat', async (req, res) => {
  const { message, history = [], mode = 'AI Generation', attachments = [] } = req.body;
  const hasAttachments = Array.isArray(attachments) && attachments.length > 0;

  if ((!message || typeof message !== 'string' || !message.trim()) && !hasAttachments) {
    return res.status(400).json({ error: 'Missing or empty "message" field.' });
  }

  // ---- SSE headers ------------------------------------------
  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no'); // disable Nginx buffering
  res.flushHeaders();

  const send = (data) => res.write(`data: ${JSON.stringify(data)}\n\n`);
  const done  = ()     => res.write('data: [DONE]\n\n');

  try {
    const rawTemp = Number(req.body.temperature ?? 1.1);
    const temp = Math.min(2.0, Math.max(0.0, Number.isFinite(rawTemp) ? rawTemp : 1.1));

    const userParts = [];

    for (const file of (Array.isArray(attachments) ? attachments : [])) {
      if (!file?.data || !file?.mimeType) continue;
      if (file.isText) {
        userParts.push({
          text: `\n--- Attached File: ${file.name} ---\n${file.data}\n`
        });
      } else {
        userParts.push({
          inlineData: {
            data: file.data,
            mimeType: file.mimeType
          }
        });
      }
    }

    userParts.push({
      text: message?.trim() || 'Analyze the attached file(s).'
    });

    const contents = buildContents(history, userParts);
    const systemInstruction = getSystemInstruction(mode, temp);
    const response = await ai.models.generateContentStream({
      model: 'gemini-3.5-flash-lite',
      contents,
      config: {
        systemInstruction,
        temperature: temp
      }
    });

    for await (const chunk of response) {
      const text =
        chunk?.candidates?.[0]?.content?.parts?.[0]?.text ??
        chunk?.text ??
        '';
      if (text) send({ text });
    }

    done();
    res.end();
  } catch (err) {
    console.error('[Gemini Error]', err?.message || err);

    // If SSE headers are already sent we must signal the error via the stream
    if (res.headersSent) {
      send({ error: err?.message || 'Gemini API error' });
      done();
      res.end();
    } else {
      const status =
        err?.status || (err?.message?.includes('API_KEY') ? 401 : 500);
      res.status(status).json({ error: err?.message || 'Internal server error' });
    }
  }
});

// ---- Serve static assets & HTML chatbot at "/" --------------
app.use(express.static(path.resolve('public')));
app.use(express.static(__dirname));
app.get('/', (_req, res) => {
  res.sendFile(path.resolve('index.html'));
});

// ---- 404 fallback -------------------------------------------
app.use((_req, res) => res.status(404).json({ error: 'Not found' }));

// ---- Start (local dev only; Vercel uses default export) ------
if (!process.env.VERCEL) {
  app.listen(PORT, () => {
    console.log(`\n🚀  Planet Jumping AI server running at http://localhost:${PORT}`);
    console.log(`    Model  : ${MODEL}`);
    if (apiKey) {
      console.log(`    Key    : ${apiKey.slice(0, 8)}…${apiKey.slice(-4)}\n`);
    }
  });
}

export default app;
