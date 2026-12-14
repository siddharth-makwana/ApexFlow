import { useEffect, useRef, useState } from "react";
import { Alert, Box, Button, Chip, MenuItem, Paper, Select, Stack, Typography } from "@mui/material";
import MicRoundedIcon from "@mui/icons-material/MicRounded";
import StopRoundedIcon from "@mui/icons-material/StopRounded";
import { TurnMetrics, VoiceClient, VoiceState } from "../lib/voice";

interface Line {
  turn: number;
  you: string;
  answer: string;
}

const LABEL: Record<VoiceState, string> = {
  idle: "Not connected",
  connecting: "Connecting…",
  listening: "Listening",
  thinking: "Thinking",
  speaking: "Speaking (talk to interrupt)",
  error: "Error",
};

export default function VoicePanel({ privateMode, strategy }: { privateMode: boolean; strategy?: string }) {
  const [state, setState] = useState<VoiceState>("idle");
  const [lines, setLines] = useState<Line[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [last, setLast] = useState<TurnMetrics | null>(null);
  const [stt, setStt] = useState("local-whisper");
  const client = useRef<VoiceClient | null>(null);

  useEffect(() => () => client.current?.stop(), []);

  const upsert = (turn: number, patch: (l: Line) => Line) =>
    setLines((ls) => {
      const i = ls.findIndex((l) => l.turn === turn);
      if (i === -1) return [...ls, patch({ turn, you: "", answer: "" })];
      const copy = ls.slice();
      copy[i] = patch(copy[i]);
      return copy;
    });

  const begin = async () => {
    setError(null);
    setLines([]);
    client.current = new VoiceClient({
      onState: setState,
      onTranscript: (turn, text) => upsert(turn, (l) => ({ ...l, you: text })),
      onSentence: (turn, text) => upsert(turn, (l) => ({ ...l, answer: l.answer ? `${l.answer} ${text}` : text })),
      onTurnEnd: setLast,
      onError: (code, message) => setError(message ? `${code}: ${message}` : code),
    });
    await client.current.start({ stt: privateMode ? undefined : stt, privateMode, strategy });
  };

  const active = state !== "idle" && state !== "error";
  return (
    <Paper variant="outlined" sx={{ p: 1.5, mb: 2, borderRadius: "14px", bgcolor: "var(--panel)" }}>
      <Stack direction="column" spacing={1.25} alignItems="stretch">
        <Button
          variant={active ? "outlined" : "contained"}
          color={active ? "error" : "primary"}
          startIcon={active ? <StopRoundedIcon /> : <MicRoundedIcon />}
          onClick={() => (active ? client.current?.stop() : void begin())}
        >
          {active ? "End call" : "Start voice call"}
        </Button>
        <Chip label={LABEL[state]} color={state === "listening" ? "success" : "default"} size="small" sx={{ alignSelf: "flex-start" }} />
        {!active && (
          <Select size="small" fullWidth value={privateMode ? "local-whisper" : stt} disabled={privateMode} onChange={(e) => setStt(e.target.value)}>
            <MenuItem value="local-whisper">Speech-to-text: on this machine</MenuItem>
            <MenuItem value="groq-whisper">Speech-to-text: Groq (cloud)</MenuItem>
          </Select>
        )}
        {state === "speaking" && (
          <Button size="small" onClick={() => client.current?.bargeIn("button")}>
            Interrupt
          </Button>
        )}
      </Stack>
      {error && (
        <Alert severity="warning" sx={{ mt: 1.5 }}>
          {error}
        </Alert>
      )}
      <Box sx={{ mt: 1.5, maxHeight: 220, overflowY: "auto" }}>
        {lines.map((l) => (
          <Box key={l.turn} sx={{ mb: 1 }}>
            <Typography variant="body2">
              <strong>You:</strong> {l.you || "…"}
            </Typography>
            <Typography variant="body2" color="text.secondary">
              <strong>ApexFlow:</strong> {l.answer || "…"}
            </Typography>
          </Box>
        ))}
      </Box>
      {last && (
        <Typography variant="caption" color="text.secondary">
          Last turn: {last.eos_to_first_audio_ms ?? "?"} ms from end of speech to first audio (speech-to-text {last.stt_ms ?? "?"} ms,
          first token {last.to_first_token_ms ?? "?"} ms)
          {last.cancelled ? ` · interrupted, stopped in ${last.barge_in_stop_ms ?? "?"} ms` : ""}
        </Typography>
      )}
    </Paper>
  );
}
