export type ClaimVerificationStatus =
  | "supported"
  | "contradicted"
  | "insufficient_evidence"
  | "uncertain";

export type ClaimAuditStatus =
  | "uncited"
  | "invalid_citation"
  | "needs_review"
  | "candidate_supported";

export type ResearchJobStatus =
  | "starting"
  | "queued"
  | "running"
  | "completed"
  | "failed";

export interface ResearchActivitySource {
  source_id?: string;
  title?: string;
  url?: string;
  published_date?: string | null;
  excerpt?: string;
  relevance_score?: number | null;
}

export interface ResearchActivityClaim {
  claim_id?: string;
  claim?: string;
  source_ids?: string[];
  status?: ClaimVerificationStatus | string;
  confidence?: number | null;
  supporting_evidence?: string[];
  contradicting_evidence?: string[];
}

export interface ResearchActivityEvent {
  event_id?: number;
  type: string;
  title: string;
  message: string;
  created_at: string;
  query?: string;
  sources?: ResearchActivitySource[];
  claims?: ResearchActivityClaim[];
  preview?: string;
  source_count?: number;
  claim_count?: number;
  research_rounds?: number;
  status?: string;
  confidence?: number | null;
  overall_score?: number | null;
  ready_for_publication?: boolean | null;
  issues?: string[];
  count?: number;
}

export interface ResearchJobResponse {
  job_id: string;
  status: ResearchJobStatus;
  stage?: string;
  error?: string;
  events?: ResearchActivityEvent[];
  last_event_id?: number;
  report?: ResearchReport;
}

export interface ResearchRunSummary {
  run_id: number;
  created_at: string;
  question: string;
  source_count: number;
  claim_count: number;
  research_rounds: number;
  activity_events?: ResearchActivityEvent[];
}

export interface ResearchRunHistoryResponse {
  items: ResearchRunSummary[];
}

export interface EvidenceSpan {
  source_id: string;
  quote: string;
  explanation: string;
}

export interface EvidenceSource {
  id: string;
  title: string;
  url: string;
  published_date: string | null;
  docid: string | null;
  retrieved_at: string;
  search_score: number;
  relevance_score: number;
  retrieved_excerpt: string;
}

export interface ClaimAssessment {
  claim: string;
  cited_sources: string[];
  lexical_support_score: number;
  status: ClaimAuditStatus;
  reason: string;
}

export interface ClaimVerification {
  claim_id: string;
  claim: string;
  status: ClaimVerificationStatus;
  confidence: number;
  supporting_evidence: EvidenceSpan[];
  contradicting_evidence: EvidenceSpan[];
  reasoning: string;
  research_needed: boolean;
  span_warnings: string[];
}

export interface ReportReview {
  status: "reviewed" | "not_run" | "failed";
  overall_score: number | null;
  completeness_score: number | null;
  analytical_depth_score: number | null;
  citation_quality_score: number | null;
  ready_for_publication: boolean | null;
  strengths: string[];
  issues: string[];
  rationale: string;
}

export interface ResearchReport {
  question: string;
  answer: string;
  sources: EvidenceSource[];
  claims: ClaimAssessment[];
  claim_verifications: ClaimVerification[];
  report_review: ReportReview;
  limitations: string[];
  query_plan: string[];
  research_rounds: number;
  run_id: number | null;
  created_at: string;
  activity_events?: ResearchActivityEvent[];
}

export interface HealthResponse {
  status: "ok" | string;
  service: string;
}
