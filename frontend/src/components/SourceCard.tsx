import { Box, Chip, Link, Paper, Typography } from "@mui/material";
import DescriptionOutlinedIcon from "@mui/icons-material/DescriptionOutlined";
import LanguageRoundedIcon from "@mui/icons-material/LanguageRounded";
import type { ChatSource } from "../types/chat";

interface SourceCardProps {
  source: ChatSource;
  index: number;
}

const SourceCard = ({ source, index }: SourceCardProps) => {
  // Similarity scores are 0..1; cross-encoder rerank scores are raw logits (roughly -12..+10), so
  // show those as a plain number instead of a meaningless percentage.
  // A score of exactly 1 is the placeholder the server sends when a strategy does not rank (BM25 only, base RAG...).
  const unscored = source.score === 1;
  const isUnit = !unscored && source.score >= 0 && source.score <= 1;
  const scoreText = unscored ? "unranked" : isUnit ? `${Math.round(source.score * 100)}%` : `score ${source.score.toFixed(1)}`;
  const scoreLabel = unscored ? "Keyword/vector match" : isUnit
    ? source.score >= 0.8 ? "High" : source.score >= 0.6 ? "Medium" : "Low"
    : "Reranked";
  const getScoreColor = (score: number) => {
    if (unscored) return "default";
    const good = isUnit ? 0.8 : 0;
    const ok = isUnit ? 0.6 : -6;
    if (score >= good) return "success";
    if (score >= ok) return "warning";
    return "default";
  };
  const isLink =
    source.source.startsWith("http://") || source.source.startsWith("https://");

  return (
    <Paper
      variant="outlined"
      sx={{
        p: 1.5,
        borderRadius: 2,
        borderColor: "var(--outline)",
        background: "var(--panel-2)",
      }}
    >
      <Box
        sx={{
          display: "flex",
          alignItems: "center",
          gap: 1,
          mb: 0.75,
          flexWrap: "wrap",
        }}
      >
        {isLink ? (
          <LanguageRoundedIcon
            sx={{ fontSize: 18, color: "var(--brand-blue)" }}
          />
        ) : (
          <DescriptionOutlinedIcon
            sx={{ fontSize: 18, color: "var(--brand-blue)" }}
          />
        )}
        {isLink ? (
          <Link
            href={source.source}
            target="_blank"
            rel="noreferrer"
            underline="hover"
            sx={{
              fontSize: "0.875rem",
              fontWeight: 700,
              flexGrow: 1,
              minWidth: 0,
            }}
          >
            [{index + 1}] {source.source}
          </Link>
        ) : (
          <Typography
            variant="body2"
            sx={{ fontWeight: 700, flexGrow: 1, minWidth: 0 }}
          >
            [{index + 1}] {source.source}
          </Typography>
        )}
        <Chip
          size="small"
          label={scoreText}
          color={getScoreColor(source.score)}
          sx={{ fontWeight: 600 }}
        />
        <Chip
          size="small"
          label={scoreLabel}
          variant="outlined"
          sx={{ fontWeight: 600 }}
        />
      </Box>
      <Typography
        variant="body2"
        color="text.secondary"
        sx={{ lineHeight: 1.5, whiteSpace: "pre-wrap" }}
      >
        {source.preview}
      </Typography>
    </Paper>
  );
};

export default SourceCard;
