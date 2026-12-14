import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import VoicePanel from "./VoicePanel";
import {
  Alert,
  Box,
  CircularProgress,
  LinearProgress,
  Paper,
  Snackbar,
  Typography,
} from "@mui/material";
import { io, type Socket } from "socket.io-client";
import { v4 as uuidv4 } from "uuid";

import {
  ApiRequestError,
  createSession,
  fetchHealth,
  fetchSession,
  fetchStrategies,
  fetchSystemInfo,
  fetchTools,
  listSessions,
  removeSession,
  sendChatMessage,
  fetchModels,
  uploadDocument,
} from "../lib/api";
import type {
  ApiTraceStep,
  ChatMessage,
  ChatResult,
  HealthStatus,
  SessionData,
  SessionSummary,
  Strategy,
  ModelInfo,
  SystemInfo,
} from "../types/chat";
import Message from "./Message";
import Logo from "./shell/Logo";
import TopBar from "./shell/TopBar";
import RailNav, { type RailTab } from "./shell/RailNav";
import LeftPanel from "./shell/LeftPanel";
import RightPanel from "./shell/RightPanel";
import Composer from "./shell/Composer";
import { FramePacer, gapStdDev } from "../lib/framePacer";
import { StreamUnavailableError, streamChat } from "../lib/sse";

type SnackbarState = {
  open: boolean;
  message: string;
  severity: "success" | "info" | "warning" | "error";
};

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";
const API_TOKEN = import.meta.env.VITE_API_GATEWAY_TOKEN as string | undefined;
const SOCKET_URL = import.meta.env.VITE_SOCKET_URL || window.location.origin;
const STORAGE_KEYS = {
  strategy: "rag.ui.strategy",
  model: "rag.ui.model",
  privateMode: "rag.ui.private",
  websocket: "rag.ui.websocket",
  session: "rag.ui.session",
  pacer: "rag.ui.pacer",
  client: "rag.ui.client",
  titles: "rag.ui.titles",
};

const QUICK_PROMPTS = [
  "What is our mandatory minimum vacation policy?",
  "Explain the integration rate-limiting Error 5012 and how to troubleshoot it.",
  "Who is Marcus Vance and what is their role?",
  "How do support agents handle customer refund requests?",
];

const initialSnackbar: SnackbarState = {
  open: false,
  message: "",
  severity: "info",
};

const buildSystemMessage = (content?: string): ChatMessage => ({
  id: uuidv4(),
  role: "system",
  content:
    content ??
    "Production RAG assistant is ready. Select a session, choose retrieval strategy, and ask for source-backed insights.",
  timestamp: new Date().toISOString(),
});

const formatApiError = (error: unknown): string => {
  if (error instanceof ApiRequestError) {
    return error.requestId
      ? `${error.message} (request: ${error.requestId})`
      : error.message;
  }
  return error instanceof Error ? error.message : "Unexpected error";
};

const hydrateMessagesFromSession = (session: SessionData): ChatMessage[] => {
  const hydrated: ChatMessage[] = [
    buildSystemMessage("Loaded session history from server."),
  ];

  session.messages.forEach((entry) => {
    hydrated.push({
      id: uuidv4(),
      role: "user",
      content: entry.query,
      timestamp: entry.timestamp,
    });
    hydrated.push({
      id: uuidv4(),
      role: "assistant",
      content: entry.response,
      timestamp: entry.timestamp,
      strategy: entry.strategy,
    });
  });

  return hydrated;
};

const sortSessions = (items: SessionSummary[]): SessionSummary[] =>
  [...items].sort(
    (a, b) =>
      new Date(b.created_at).getTime() - new Date(a.created_at).getTime(),
  );

const DEFAULT_STRATEGIES: Strategy[] = [
  {
    id: "semantic",
    name: "Semantic",
    description: "Pure vector similarity search using embeddings",
  },
  {
    id: "hybrid",
    name: "Hybrid",
    description: "Combines semantic and keyword-based (BM25) search",
  },
  {
    id: "multi_query",
    name: "Multi Query",
    description: "Generates query variations for comprehensive retrieval",
  },
  {
    id: "decomposed",
    name: "Decomposed",
    description: "Breaks complex queries into simpler sub-queries",
  },
];

const STARTUP_TIMEOUT_MS = 8000;

const withTimeout = async <T,>(
  promise: Promise<T>,
  timeoutMs: number,
): Promise<T> => {
  return new Promise<T>((resolve, reject) => {
    const timeoutId = window.setTimeout(() => {
      reject(new Error(`Timed out after ${timeoutMs} ms`));
    }, timeoutMs);

    promise
      .then((value) => {
        window.clearTimeout(timeoutId);
        resolve(value);
      })
      .catch((error) => {
        window.clearTimeout(timeoutId);
        reject(error);
      });
  });
};

const readStorage = (key: string): string | null => {
  if (typeof window === "undefined") {
    return null;
  }
  return window.localStorage.getItem(key);
};

const writeStorage = (key: string, value: string): void => {
  if (typeof window === "undefined") {
    return;
  }
  window.localStorage.setItem(key, value);
};

// Anonymous per-browser id (no auth until Step 4): scopes long-term memory, not a security boundary.
const getClientId = (): string => {
  let id = readStorage(STORAGE_KEYS.client);
  if (!id) {
    id = uuidv4();
    writeStorage(STORAGE_KEYS.client, id);
  }
  return id;
};

const ChatInterface = () => {
  const [messages, setMessages] = useState<ChatMessage[]>([
    buildSystemMessage(),
  ]);
  const [inputValue, setInputValue] = useState("");
  const [streamBuffer, setStreamBuffer] = useState("");
  const [isResponding, setIsResponding] = useState(false);
  const [isInitializing, setIsInitializing] = useState(true);
  const [isLoadingSession, setIsLoadingSession] = useState(false);

  const [sessionId, setSessionId] = useState(
    readStorage(STORAGE_KEYS.session) ?? "",
  );
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [strategies, setStrategies] = useState<Strategy[]>([]);
  const [strategy, setStrategy] = useState(
    readStorage(STORAGE_KEYS.strategy) ?? "hybrid",
  );

  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelId, setModelId] = useState(readStorage(STORAGE_KEYS.model) ?? "");
  const [leftTab, setLeftTab] = useState<RailTab>("chats");
  const [leftOpen, setLeftOpen] = useState(true);
  const [rightOpen, setRightOpen] = useState(true);
  const [titles, setTitles] = useState<Record<string, string>>(() => {
    try {
      return JSON.parse(readStorage(STORAGE_KEYS.titles) ?? "{}") as Record<string, string>;
    } catch {
      return {};
    }
  });
  const [privateMode, setPrivateMode] = useState(
    readStorage(STORAGE_KEYS.privateMode) === "1",
  );

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null);
  const [backendTools, setBackendTools] = useState<string[]>([]);

  const [pacerOn, setPacerOn] = useState(
    readStorage(STORAGE_KEYS.pacer) !== "false",
  );
  const abortRef = useRef<AbortController | null>(null);
  const pacerRef = useRef<FramePacer | null>(null);
  const renderLogRef = useRef<number[]>([]);
  const [isSocketConnected, setIsSocketConnected] = useState(false);
  const [useWebsocket, setUseWebsocket] = useState(
    readStorage(STORAGE_KEYS.websocket) !== "false",
  );
  const [isOnline, setIsOnline] = useState(
    typeof navigator !== "undefined" ? navigator.onLine : true,
  );

  const [snackbar, setSnackbar] = useState<SnackbarState>(initialSnackbar);
  const [degradedNotice, setDegradedNotice] = useState<string>("");

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const socketRef = useRef<Socket | null>(null);
  const sessionIdRef = useRef<string>(sessionId);
  const activeSocketSessionRef = useRef<string>("");
  const hasAnnouncedSocketRef = useRef(false);
  const hasWarnedSocketFallbackRef = useRef(false);
  const hasWarnedApiAvailabilityRef = useRef(false);

  const notify = useCallback(
    (message: string, severity: SnackbarState["severity"]) => {
      setSnackbar({ open: true, message, severity });
    },
    [],
  );

  const loadSession = useCallback(
    async (targetSessionId: string, showToast = true) => {
      if (!targetSessionId) {
        return;
      }

      try {
        setIsLoadingSession(true);
        const session = await fetchSession(targetSessionId);
        setSessionId(targetSessionId);
        writeStorage(STORAGE_KEYS.session, targetSessionId);

        if (session.messages.length === 0) {
          setMessages([
            buildSystemMessage("New session active. Start chatting."),
          ]);
        } else {
          setMessages(hydrateMessagesFromSession(session));
        }

        if (showToast) {
          notify("Session loaded", "success");
        }
      } catch (error) {
        notify(formatApiError(error), "error");
      } finally {
        setIsLoadingSession(false);
      }
    },
    [notify],
  );

  const refreshHealth = useCallback(
    async (showToast = false) => {
      try {
        const status = await fetchHealth();
        setHealth(status);
        if (status.backend_api_available) {
          setDegradedNotice("");
          hasWarnedApiAvailabilityRef.current = false;
        } else {
          setDegradedNotice(
            "Backend API is unreachable. UI remains available, but live data features may fail.",
          );
          if (!hasWarnedApiAvailabilityRef.current) {
            notify(
              "Backend API is unreachable. UI will continue in degraded mode.",
              "warning",
            );
            hasWarnedApiAvailabilityRef.current = true;
          }
        }
        if (showToast) {
          notify("Health status refreshed", "info");
        }
      } catch (error) {
        setDegradedNotice(
          "Backend API is unreachable. UI remains available, but live data features may fail.",
        );
        if (!hasWarnedApiAvailabilityRef.current || showToast) {
          notify(
            "Backend API is unreachable. UI will continue in degraded mode.",
            "warning",
          );
          hasWarnedApiAvailabilityRef.current = true;
        }
        if (showToast) {
          notify(formatApiError(error), "error");
        }
      }
    },
    [notify],
  );

  const refreshSessions = useCallback(async () => {
    try {
      const sessionItems = await listSessions();
      setSessions(sortSessions(sessionItems));
    } catch (error) {
      setDegradedNotice(
        "Unable to refresh sessions right now. Backend connectivity may be down.",
      );
    }
  }, []);

  // Per-commit timestamps of the streamed text: lets render smoothness be measured in the browser.
  useEffect(() => {
    if (streamBuffer) {
      renderLogRef.current.push(performance.now());
    }
  }, [streamBuffer]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamBuffer]);

  useEffect(() => {
    writeStorage(STORAGE_KEYS.privateMode, privateMode ? "1" : "0");
    fetchModels(privateMode)
      .then(({ models: list, default: def }) => {
        setModels(list);
        setModelId((cur) =>
          list.some((m) => m.id === cur) ? cur : (list[0]?.id ?? def ?? ""),
        );
      })
      .catch(() => setModels([]));
  }, [privateMode]);

  useEffect(() => {
    if (modelId) writeStorage(STORAGE_KEYS.model, modelId);
  }, [modelId]);

  useEffect(() => {
    writeStorage(STORAGE_KEYS.strategy, strategy);
  }, [strategy]);

  useEffect(() => {
    writeStorage(STORAGE_KEYS.websocket, String(useWebsocket));
  }, [useWebsocket]);

  useEffect(() => {
    if (sessionId) {
      writeStorage(STORAGE_KEYS.session, sessionId);
    }
    sessionIdRef.current = sessionId;
  }, [sessionId]);

  useEffect(() => {
    const handleOnline = () => {
      setIsOnline(true);
      notify("Network restored", "success");
    };
    const handleOffline = () => {
      setIsOnline(false);
      notify(
        "You are offline. Requests will fail until connection returns.",
        "warning",
      );
    };

    window.addEventListener("online", handleOnline);
    window.addEventListener("offline", handleOffline);

    return () => {
      window.removeEventListener("online", handleOnline);
      window.removeEventListener("offline", handleOffline);
    };
  }, [notify]);

  useEffect(() => {
    if (!useWebsocket || !isOnline) {
      socketRef.current?.disconnect();
      socketRef.current = null;
      setIsSocketConnected(false);
      return;
    }

    const socket = io(SOCKET_URL, {
      path: "/socket.io",
      withCredentials: true, // sends the auth cookie with the handshake
      transports: ["websocket", "polling"],
      timeout: 10000,
      reconnection: false,
      reconnectionAttempts: 0,
      reconnectionDelay: 500,
      reconnectionDelayMax: 5000,
    });

    socketRef.current = socket;

    socket.on("connect", () => {
      setIsSocketConnected(true);
      if (sessionIdRef.current) {
        socket.emit("join_session", { session_id: sessionIdRef.current });
        activeSocketSessionRef.current = sessionIdRef.current;
      }
      if (!hasAnnouncedSocketRef.current) {
        notify("Real-time channel connected", "success");
        hasAnnouncedSocketRef.current = true;
      }
    });

    socket.on("disconnect", () => {
      setIsSocketConnected(false);
    });

    socket.on("connect_error", () => {
      setIsSocketConnected(false);
      setUseWebsocket(false);
      setDegradedNotice(
        "Realtime channel is unavailable. Falling back to REST mode.",
      );
      if (!hasWarnedSocketFallbackRef.current) {
        notify("Socket unavailable. Using REST transport.", "warning");
        hasWarnedSocketFallbackRef.current = true;
      }
      socket.disconnect();
    });

    socket.on("response_chunk", (data: { chunk: string }) => {
      setStreamBuffer((prev) => prev + data.chunk);
    });

    socket.on(
      "response_complete",
      (data: {
        response: string;
        strategy?: string;
        sources?: ChatResult["sources"];
        metadata?: ChatResult["metadata"];
        api_chain_trace?: ApiTraceStep[];
      }) => {
        setIsResponding(false);
        setStreamBuffer("");

        setMessages((prev) => [
          ...prev,
          {
            id: uuidv4(),
            role: "assistant",
            content: data.response,
            timestamp: new Date().toISOString(),
            strategy: data.strategy,
            sources: data.sources,
            metadata: data.metadata,
            apiChainTrace: data.api_chain_trace ?? [],
          },
        ]);
        void refreshSessions();
      },
    );

    socket.on("error", (data: { message?: string }) => {
      setIsResponding(false);
      setStreamBuffer("");
      setUseWebsocket(false);
      setDegradedNotice(
        "Realtime channel failed. Switched to REST mode automatically.",
      );
      notify(
        data.message || "Unknown socket error. Switched to REST.",
        "error",
      );
      socket.disconnect();
    });

    return () => {
      socket.disconnect();
    };
  }, [isOnline, notify, refreshSessions, useWebsocket]);

  useEffect(() => {
    if (!sessionId || !socketRef.current?.connected) {
      return;
    }

    const socket = socketRef.current;
    if (
      activeSocketSessionRef.current &&
      activeSocketSessionRef.current !== sessionId
    ) {
      socket.emit("leave_session", {
        session_id: activeSocketSessionRef.current,
      });
    }

    socket.emit("join_session", { session_id: sessionId });
    activeSocketSessionRef.current = sessionId;
  }, [sessionId]);

  useEffect(() => {
    let isMounted = true;

    const initialize = async () => {
      setIsInitializing(true);
      try {
        const [
          strategiesResult,
          healthResult,
          systemInfoResult,
          toolsResult,
          sessionsResult,
        ] = await Promise.allSettled([
          withTimeout(fetchStrategies(), STARTUP_TIMEOUT_MS),
          withTimeout(fetchHealth(), STARTUP_TIMEOUT_MS),
          withTimeout(fetchSystemInfo(), STARTUP_TIMEOUT_MS),
          withTimeout(fetchTools(), STARTUP_TIMEOUT_MS),
          withTimeout(listSessions(), STARTUP_TIMEOUT_MS),
        ]);

        if (!isMounted) {
          return;
        }

        const loadedStrategies =
          strategiesResult.status === "fulfilled"
            ? strategiesResult.value
            : DEFAULT_STRATEGIES;
        setStrategies(loadedStrategies);

        if (healthResult.status === "fulfilled") {
          setHealth(healthResult.value);
          if (healthResult.value.backend_api_available) {
            setDegradedNotice("");
          }
        }
        if (systemInfoResult.status === "fulfilled") {
          setSystemInfo(systemInfoResult.value);
        }
        if (toolsResult.status === "fulfilled") {
          setBackendTools(toolsResult.value.tools);
        }

        const sorted =
          sessionsResult.status === "fulfilled"
            ? sortSessions(sessionsResult.value)
            : [];
        setSessions(sorted);

        const preferredStrategy =
          readStorage(STORAGE_KEYS.strategy) ?? "hybrid";
        const strategyExists = loadedStrategies.some(
          (item) => item.id === preferredStrategy,
        );
        if (!strategyExists && loadedStrategies.length > 0) {
          setStrategy(loadedStrategies[0].id);
        }

        const persistedSessionId = readStorage(STORAGE_KEYS.session);
        const availableSessionId =
          persistedSessionId &&
          sorted.some((item) => item.session_id === persistedSessionId)
            ? persistedSessionId
            : "";

        if (availableSessionId) {
          await loadSession(availableSessionId, false);
        } else {
          try {
            const newSessionId = await withTimeout(
              createSession(),
              STARTUP_TIMEOUT_MS,
            );
            if (!isMounted) {
              return;
            }
            setSessionId(newSessionId);
            setMessages([
              buildSystemMessage(
                "New session created. Ask your first question.",
              ),
            ]);
            await refreshSessions();
          } catch {
            setMessages([
              buildSystemMessage(
                "Backend is currently unavailable. UI is loaded in read-only/degraded mode. Use Refresh Health to retry connectivity.",
              ),
            ]);
            setDegradedNotice(
              "Backend API is unreachable. UI remains available, but chat/session actions will fail until services recover.",
            );
          }
        }

        const failedBootstrap =
          strategiesResult.status === "rejected" ||
          healthResult.status === "rejected" ||
          systemInfoResult.status === "rejected" ||
          toolsResult.status === "rejected" ||
          sessionsResult.status === "rejected";

        if (failedBootstrap && !hasWarnedApiAvailabilityRef.current) {
          notify(
            "Some backend services are unavailable. Interface is running in degraded mode.",
            "warning",
          );
          hasWarnedApiAvailabilityRef.current = true;
          setDegradedNotice(
            (previous) =>
              previous ||
              "Some backend services are unavailable. Core UI is still operational.",
          );
        }
      } catch (error) {
        notify(formatApiError(error), "error");
        setMessages([
          buildSystemMessage(
            "System initialized with partial data. Retry with Refresh Health.",
          ),
        ]);
      } finally {
        if (isMounted) {
          setIsInitializing(false);
        }
      }
    };

    void initialize();

    return () => {
      isMounted = false;
    };
  }, [loadSession, notify, refreshSessions]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      void refreshHealth();
    }, 30000);

    return () => {
      window.clearInterval(timer);
    };
  }, [refreshHealth]);

  const sendViaRest = useCallback(
    async (query: string) => {
      const result = await sendChatMessage({
        query,
        strategy,
        sessionId,
        model: modelId || undefined,
        privateMode,
        userId: getClientId(),
      });

      setMessages((prev) => [
        ...prev,
        {
          id: uuidv4(),
          role: "assistant",
          content: result.response,
          timestamp: new Date().toISOString(),
          strategy: result.strategy,
          sources: result.sources,
          metadata: result.metadata,
          apiChainTrace: result.api_chain_trace ?? [],
        },
      ]);
    },
    [sessionId, strategy, modelId, privateMode],
  );

  const sendViaStream = useCallback(
    async (query: string) => {
      const controller = new AbortController();
      abortRef.current = controller;
      renderLogRef.current = [];
      setStreamBuffer("");
      const sentAt = performance.now();
      let firstTokenAt: number | null = null;
      let received = false;
      let sources: ChatResult["sources"] = [];
      const trace: ApiTraceStep[] = [];
      let final: { final_text: string; metadata: Record<string, unknown> } | null = null;
      let serverError: string | null = null;

      const pacer = new FramePacer({ enabled: pacerOn, onText: setStreamBuffer });
      pacerRef.current = pacer;

      const commit = (content: string, extra: ChatMessage["metadata"], stopped: boolean) => {
        const commits = renderLogRef.current.length;
        const metadata: ChatMessage["metadata"] = {
          ...(final?.metadata as ChatMessage["metadata"]),
          ...extra,
          stopped,
          paced: pacerOn,
          client_ttft_ms: firstTokenAt === null ? undefined : Math.round(firstTokenAt - sentAt),
          frame_gap_std_ms: Math.round(gapStdDev(renderLogRef.current) * 10) / 10,
          frame_commits: commits,
        };
        // Exposed so smoothness can be measured in a real browser (paced vs unpaced).
        const w = window as unknown as { __apexStreamLog?: unknown[] };
        (w.__apexStreamLog ??= []).push({
          paced: pacerOn,
          stopped,
          clientTtftMs: metadata.client_ttft_ms,
          gapStdMs: metadata.frame_gap_std_ms,
          commits,
          frameTimes: [...renderLogRef.current],
        });
        setStreamBuffer("");
        setMessages((prev) => [
          ...prev,
          {
            id: uuidv4(),
            role: "assistant",
            content,
            timestamp: new Date().toISOString(),
            sources,
            metadata,
            apiChainTrace: trace,
          },
        ]);
      };

      try {
        await streamChat(
          {
            query,
            strategy,
            sessionId,
            model: modelId || undefined,
            privateMode,
            userId: getClientId(),
          },
          (e) => {
            received = true;
            if (e.event === "tool_call") trace.push(e.data as ApiTraceStep);
            else if (e.event === "sources") sources = e.data.sources as ChatResult["sources"];
            else if (e.event === "token") {
              if (firstTokenAt === null) firstTokenAt = performance.now();
              pacer.push(e.data.text);
            } else if (e.event === "done") final = e.data;
            else if (e.event === "error") serverError = e.data.message;
          },
          controller.signal,
          API_BASE,
          API_TOKEN,
        );
      } catch (error) {
        if ((error as Error).name === "AbortError") {
          // Stop pressed: keep what the user already saw, mark it, and tell the server nothing.
          const shown = pacer.text;
          pacer.cancel();
          if (shown) commit(shown, undefined, true);
          else setStreamBuffer("");
          return;
        }
        pacer.cancel();
        setStreamBuffer("");
        if (error instanceof StreamUnavailableError && !received) {
          await sendViaRest(query); // stream route unreachable (old proxy?): fall back
          return;
        }
        throw error;
      } finally {
        abortRef.current = null;
      }

      if (serverError) {
        pacer.cancel();
        setStreamBuffer("");
        throw new Error(serverError);
      }
      if (final) {
        const done: { final_text: string; metadata: Record<string, unknown> } = final;
        // Let the pacer finish revealing, then swap in the server's canonical text (it may
        // differ from the streamed text, e.g. a normalised "I don't have that information").
        await new Promise<void>((resolve) => pacer.finish(resolve));
        commit(done.final_text, undefined, false);
      } else {
        pacer.cancel();
        setStreamBuffer("");
        throw new Error("The response stream ended unexpectedly.");
      }
    },
    [sessionId, strategy, modelId, privateMode, pacerOn, sendViaRest],
  );

  const handleStop = () => {
    abortRef.current?.abort();
  };

  const handleSend = async () => {
    const query = inputValue.trim();
    if (!query || isResponding || isInitializing || isLoadingSession) {
      return;
    }

    if (!sessionId) {
      notify("Session not ready yet. Please wait a moment.", "warning");
      return;
    }

    setInputValue("");
    setIsResponding(true);

    setMessages((prev) => [
      ...prev,
      {
        id: uuidv4(),
        role: "user",
        content: query,
        timestamp: new Date().toISOString(),
      },
    ]);

    try {
      if (isOnline) {
        await sendViaStream(query);
      } else {
        await sendViaRest(query);
      }
      setIsResponding(false);
      await refreshSessions();
    } catch (error) {
      setIsResponding(false);
      setStreamBuffer("");
      notify(formatApiError(error), "error");
      setDegradedNotice(
        "Request failed. Backend API may be unavailable. Please retry after services recover.",
      );
    }
  };

  const handleRefreshHealth = async () => {
    await refreshHealth(true);
  };

  const handleUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }

    try {
      const result = await uploadDocument(file);
      notify(
        `${result.filename} indexed (${result.added_chunks} chunks)`,
        "success",
      );
    } catch (error) {
      notify(formatApiError(error), "error");
    } finally {
      event.target.value = "";
    }
  };

  const handleCreateSession = async () => {
    try {
      setIsLoadingSession(true);
      const newSessionId = await createSession();
      setSessionId(newSessionId);
      setMessages([
        buildSystemMessage("New session created. Start a fresh conversation."),
      ]);
      setStreamBuffer("");
      setInputValue("");
      await refreshSessions();
      notify("New session created", "success");
    } catch (error) {
      notify(formatApiError(error), "error");
    } finally {
      setIsLoadingSession(false);
    }
  };

  const handleDeleteSession = async (targetSessionId: string) => {
    const confirmed = window.confirm(
      "Delete this session and its server-side history?",
    );
    if (!confirmed) {
      return;
    }

    try {
      await removeSession(targetSessionId);
      notify("Session deleted", "info");

      if (targetSessionId === sessionId) {
        const replacementSessionId = await createSession();
        setSessionId(replacementSessionId);
        setMessages([
          buildSystemMessage("Current session deleted. New session started."),
        ]);
      }

      await refreshSessions();
    } catch (error) {
      notify(formatApiError(error), "error");
    }
  };

  const handleCopyLatestResponse = async () => {
    const latestAssistant = [...messages]
      .reverse()
      .find((message) => message.role === "assistant");
    if (!latestAssistant?.content) {
      notify("No assistant response available to copy", "warning");
      return;
    }

    try {
      await navigator.clipboard.writeText(latestAssistant.content);
      notify("Latest response copied to clipboard", "success");
    } catch (error) {
      notify(formatApiError(error), "error");
    }
  };

  const latestTrace = useMemo<ApiTraceStep[]>(
    () =>
      [...messages]
        .reverse()
        .find(
          (message) =>
            message.role === "assistant" && message.apiChainTrace?.length,
        )?.apiChainTrace ?? [],
    [messages],
  );

  // A chat's title is its first question (kept in this browser only; the server stores no titles).
  useEffect(() => {
    if (!sessionId || titles[sessionId]) return;
    const first = messages.find((m) => m.role === "user");
    if (!first) return;
    const next = { ...titles, [sessionId]: first.content.replace(/\s+/g, " ").slice(0, 48) };
    setTitles(next);
    writeStorage(STORAGE_KEYS.titles, JSON.stringify(next));
  }, [messages, sessionId, titles]);

  const conversation = messages.filter((m) => m.role !== "system");
  const emptyChat = conversation.length === 0 && !isResponding && !isInitializing && !isLoadingSession;
  const title = titles[sessionId] || "New chat";
  const activeModel = models.find((m) => m.id === modelId);
  const voiceOpen = leftOpen && leftTab === "voice";

  const onRailTab = (t: RailTab) => {
    if (t === leftTab && leftOpen) setLeftOpen(false);
    else {
      setLeftTab(t);
      setLeftOpen(true);
    }
  };

  return (
    <Box sx={{ height: "100dvh", display: "flex", flexDirection: "column", bgcolor: "var(--bg)", overflow: "hidden" }}>
      <TopBar
        title={title}
        onToggleLeft={() => setLeftOpen((v) => !v)}
        onToggleRight={() => setRightOpen((v) => !v)}
        onCopy={() => void handleCopyLatestResponse()}
        realtime={isSocketConnected}
        online={isOnline}
      />
      <Box sx={{ flex: 1, minHeight: 0, display: "flex" }}>
        <Box sx={{ display: { xs: "none", sm: "flex" } }}>
          <RailNav tab={leftTab} onTab={onRailTab} />
        </Box>
        {leftOpen && (
          <Box sx={{ display: { xs: "none", md: "flex" }, minHeight: 0 }}>
            <LeftPanel
              tab={leftTab}
              sessions={sessions}
              titles={titles}
              sessionId={sessionId}
              onOpen={(id) => void loadSession(id)}
              onDelete={(id) => void handleDeleteSession(id)}
              onNew={() => void handleCreateSession()}
              models={models}
              modelId={modelId}
              onModel={setModelId}
              privateMode={privateMode}
              onPrivate={setPrivateMode}
              strategies={strategies}
              strategy={strategy}
              onStrategy={setStrategy}
              pacerOn={pacerOn}
              onPacer={(v) => {
                setPacerOn(v);
                writeStorage(STORAGE_KEYS.pacer, String(v));
              }}
              useWebsocket={useWebsocket}
              onTransport={setUseWebsocket}
              tools={backendTools}
              disabled={isInitializing}
              voice={
                <Box>
                  <Typography sx={{ fontSize: 12, fontWeight: 700, letterSpacing: 0.6, textTransform: "uppercase", color: "var(--muted)", mb: 1 }}>
                    Voice call
                  </Typography>
                  <Typography sx={{ fontSize: 13, color: "var(--muted)", mb: 1.5 }}>
                    Talk to ApexFlow. It uses the model and strategy chosen below the chat box, and you can interrupt it.
                  </Typography>
                  <VoicePanel privateMode={privateMode} strategy={strategy} />
                </Box>
              }
            />
          </Box>
        )}

        <Box
          component="main"
          sx={{
            flex: 1,
            minWidth: 0,
            display: "flex",
            flexDirection: "column",
            bgcolor: "var(--panel)",
            border: "1px solid var(--border)",
            borderRadius: "18px",
            mb: 1.5,
            mr: rightOpen ? 0 : 1.5,
            ml: { xs: 1.5, sm: leftOpen ? 0 : 0 },
            overflow: "hidden",
            backgroundImage: "radial-gradient(var(--grid) 1px, transparent 1px)",
            backgroundSize: "22px 22px",
          }}
        >
          {degradedNotice ? (
            <Alert severity="warning" variant="outlined" sx={{ m: 1.5 }}>
              {degradedNotice}
            </Alert>
          ) : null}

          <Box sx={{ flexGrow: 1, minHeight: 0, overflowY: "auto", px: { xs: 1.5, md: 3 }, py: 2 }}>
            {isInitializing ? (
              <Box sx={{ py: 8, textAlign: "center" }}>
                <CircularProgress size={30} />
                <Typography variant="body2" color="text.secondary" sx={{ mt: 1.5 }}>
                  Starting up...
                </Typography>
              </Box>
            ) : emptyChat ? (
              <Box sx={{ height: "100%", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", textAlign: "center", pb: 6 }}>
                <Logo size={64} radius={18} />
                <Typography className="display-font" sx={{ fontSize: 30, fontWeight: 700, mt: 2.5 }}>
                  Ask ApexFlow anything.
                </Typography>
                <Typography sx={{ color: "var(--muted)", mt: 1, maxWidth: 480 }}>
                  Answers come from your documents and live company data, using the model and retrieval strategy you pick.
                </Typography>
              </Box>
            ) : (
              <Box sx={{ maxWidth: 820, mx: "auto", display: "grid", gap: 1.5 }}>
                {messages.map((message) => (
                  <Message key={message.id} message={message} />
                ))}
                {isResponding && (
                  <Paper elevation={0} sx={{ p: 2, borderRadius: 3, border: "1px solid var(--border)", bgcolor: "var(--panel)" }}>
                    <Typography variant="subtitle2" sx={{ mb: 1, fontWeight: 700 }}>
                      ApexFlow is answering...
                    </Typography>
                    {streamBuffer ? (
                      <Typography variant="body1" sx={{ whiteSpace: "pre-wrap", lineHeight: 1.7 }}>
                        {streamBuffer}
                        <Box component="span" className="blinking-cursor" sx={{ ml: 0.5 }}>
                          |
                        </Box>
                      </Typography>
                    ) : (
                      <LinearProgress sx={{ borderRadius: 999 }} />
                    )}
                  </Paper>
                )}
                {isLoadingSession && (
                  <Typography variant="body2" color="text.secondary">
                    Loading chat history...
                  </Typography>
                )}
                <div ref={messagesEndRef} />
              </Box>
            )}
          </Box>

          <Box sx={{ px: { xs: 1.5, md: 3 }, pb: 1.5, pt: 0.5 }}>
            <input ref={fileInputRef} type="file" hidden onChange={handleUpload} accept=".txt,.md,.pdf,.docx" />
            <Composer
              value={inputValue}
              onChange={setInputValue}
              onSend={() => void handleSend()}
              onStop={handleStop}
              responding={isResponding}
              disabled={isResponding || isInitializing}
              onUpload={() => fileInputRef.current?.click()}
              onVoice={() => {
                setLeftTab("voice");
                setLeftOpen(true);
              }}
              voiceOpen={voiceOpen}
              models={models}
              modelId={modelId}
              onModel={setModelId}
              strategies={strategies}
              strategy={strategy}
              onStrategy={setStrategy}
              statusLeft={`${activeModel ? `${activeModel.display_name} · ${activeModel.badge}` : "No model"} · Enter to send`}
              statusRight={privateMode ? "Private mode · local only" : health?.rag_engine_ready ? "Engine ready" : "Engine warming"}
            />
          </Box>
        </Box>

        {rightOpen && (
          <Box sx={{ display: { xs: "none", lg: "flex" }, minHeight: 0, mb: 1.5, mr: 1.5, ml: 1.5, "& > aside": { borderRadius: "18px", border: "1px solid var(--border)" } }}>
            <RightPanel
              prompts={QUICK_PROMPTS}
              onPick={(text) => setInputValue(text)}
              onClose={() => setRightOpen(false)}
              trace={latestTrace}
              onRefresh={() => void handleRefreshHealth()}
              health={health}
              info={systemInfo}
              modelName={activeModel?.display_name}
            />
          </Box>
        )}
      </Box>

      <Snackbar
        open={snackbar.open}
        autoHideDuration={4000}
        onClose={() => setSnackbar((prev) => ({ ...prev, open: false }))}
        anchorOrigin={{ vertical: "bottom", horizontal: "right" }}
      >
        <Alert severity={snackbar.severity} variant="filled" onClose={() => setSnackbar((prev) => ({ ...prev, open: false }))}>
          {snackbar.message}
        </Alert>
      </Snackbar>
    </Box>
  );
};

export default ChatInterface;
