<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { getHealth, getResearchRun, listResearchRuns, runResearch } from "./api/research";
import { renderMarkdown } from "./markdown";
import type {
  ClaimVerification,
  ResearchActivityEvent,
  ResearchReport,
  ResearchRunSummary,
} from "./types/research";
import { isAuthConfigured, onAuthState, renderGoogleButton, signOutUser } from "./auth";

type ApiStatus = "checking" | "online" | "offline";

const question = ref("");
const report = ref<ResearchReport | null>(null);
const isRunning = ref(false);
const researchStage = ref("Submitting your request to the research queue");
const errorMessage = ref("");
const activityEvents = ref<ResearchActivityEvent[]>([]);
const activeView = ref<"workspace" | "history">("workspace");
const historyRuns = ref<ResearchRunSummary[]>([]);
const historyLoading = ref(false);
const historyError = ref("");
const loadingRunId = ref<number | null>(null);
const apiStatus = ref<ApiStatus>("checking");
const authConfigured = isAuthConfigured();
const authUser = ref<string | null>(null);
const authReady = ref(false);
const authError = ref("");
const googleButton = ref<HTMLElement | null>(null);
const unsubscribeAuth = ref<(() => void) | null>(null);
onBeforeUnmount(() => unsubscribeAuth.value?.());

onMounted(() => {
  unsubscribeAuth.value = onAuthState((token) => {
    authUser.value = token ? "Google account" : null;
    authReady.value = true;
  });
  watch([authReady, authUser], async () => {
    await nextTick();
    if (!authUser.value && authReady.value && googleButton.value) renderGoogleButton(googleButton.value);
  }, { immediate: true });
});

const canSubmit = computed(() => question.value.trim().length >= 8 && !isRunning.value);
const supportedCount = computed(
  () => report.value?.claim_verifications.filter((claim) => claim.status === "supported").length ?? 0,
);
const unresolvedCount = computed(
  () =>
    report.value?.claim_verifications.filter(
      (claim) => claim.status === "uncertain" || claim.status === "insufficient_evidence",
    ).length ?? 0,
);

onMounted(async () => {
  try {
    await getHealth();
    apiStatus.value = "online";
  } catch {
    apiStatus.value = "offline";
  }
});

async function logout(): Promise<void> {
  signOutUser();
  report.value = null;
  activityEvents.value = [];
  historyRuns.value = [];
  question.value = "";
  activeView.value = "workspace";
}

async function openHistory(): Promise<void> {
  activeView.value = "history";
  historyError.value = "";
  historyLoading.value = true;
  try {
    const response = await listResearchRuns(50);
    historyRuns.value = response.items;
    apiStatus.value = "online";
  } catch (error) {
    historyError.value = error instanceof Error ? error.message : "Could not load your research history.";
  } finally {
    historyLoading.value = false;
  }
}

function showWorkspace(): void {
  activeView.value = "workspace";
}

async function openSavedRun(run: ResearchRunSummary): Promise<void> {
  loadingRunId.value = run.run_id;
  historyError.value = "";
  try {
    const savedReport = await getResearchRun(run.run_id);
    report.value = savedReport;
    activityEvents.value = savedReport.activity_events || run.activity_events || [];
    question.value = "";
    errorMessage.value = "";
    activeView.value = "workspace";
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (error) {
    historyError.value = error instanceof Error ? error.message : "Could not open this research report.";
  } finally {
    loadingRunId.value = null;
  }
}

async function submitResearch(): Promise<void> {
  const submittedQuestion = question.value.trim();
  if (submittedQuestion.length < 8 || isRunning.value) return;

  errorMessage.value = "";
  report.value = null;
  activityEvents.value = [];
  activeView.value = "workspace";
  researchStage.value = "Submitting your request to the research queue";
  isRunning.value = true;

  try {
    report.value = await runResearch(submittedQuestion, (job) => {
      researchStage.value = job.stage || (
        job.status === "queued"
          ? "Waiting for GPU capacity"
          : job.status === "running"
            ? "Research is running"
            : "Submitting your research request"
      );
      if (job.events?.length) activityEvents.value = job.events;
    });
    activityEvents.value = report.value.activity_events || activityEvents.value;
    apiStatus.value = "online";
    void listResearchRuns(50).then((response) => {
      historyRuns.value = response.items;
    }).catch(() => undefined);
  } catch (error) {
    errorMessage.value =
      error instanceof Error ? error.message : "An unexpected error occurred while running research.";
    apiStatus.value = "offline";
  } finally {
    isRunning.value = false;
  }
}

function startNewResearch(): void {
  activeView.value = "workspace";
  report.value = null;
  activityEvents.value = [];
  researchStage.value = "Submitting your request to the research queue";
  errorMessage.value = "";
  question.value = "";
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function statusLabel(status: ClaimVerification["status"]): string {
  const labels: Record<ClaimVerification["status"], string> = {
    supported: "Supported",
    contradicted: "Contradicted",
    insufficient_evidence: "Insufficient evidence",
    uncertain: "Uncertain",
  };
  return labels[status];
}

function formatPercent(value: number): string {
  return String(Math.round(value * 100)) + "%";
}

function formatReviewScore(value: number | null): string {
  return value === null ? "Not scored" : value.toFixed(1) + " / 5";
}

function renderContent(value: string | null | undefined): string {
  return renderMarkdown(value);
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value
    : new Intl.DateTimeFormat(undefined, {
        dateStyle: "medium",
        timeStyle: "short",
      }).format(date);
}
</script>

<template>
  <section v-if="!authReady" class="auth-screen"><div class="auth-panel"><strong>researcher</strong><p>Loading account session…</p></div></section>
  <section v-else-if="!authConfigured || !authUser" class="auth-screen">
    <div class="auth-panel">
      <div class="auth-brand"><span class="brand-mark">✦</span><div><strong>researcher</strong><small>INTELLIGENCE WORKSPACE</small></div></div>
      <div class="section-kicker">ACCOUNT ACCESS</div>
      <h1>Welcome back.</h1>
      <p v-if="!authConfigured" class="auth-error">Google sign-in is not configured. Add your Google OAuth Web client ID to the Netlify environment variables.</p>
      <template v-else>
        <p>Sign in securely using your Google account.</p>
        <div ref="googleButton" class="google-signin-button"></div>
        <p v-if="authError" class="auth-error">{{ authError }}</p>
      </template>
    </div>
  </section>
  <div v-else class="app-shell">
    <aside class="sidebar">
      <a class="brand" href="#" aria-label="Researcher workspace home" @click.prevent="startNewResearch">
        <span class="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 36 36" fill="none">
            <path d="M18 4.5 30 11.25v13.5L18 31.5 6 24.75v-13.5L18 4.5Z" stroke="currentColor" stroke-width="1.7"/>
            <path d="m12 20.5 4.2-9 7.8 13.4M10 23h16" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>
            <circle cx="18" cy="18" r="2.2" fill="currentColor"/>
          </svg>
        </span>
        <span class="brand-copy">
          <strong>researcher</strong>
          <small>INTELLIGENCE WORKSPACE</small>
        </span>
      </a>

      <div class="sidebar-label">WORKSPACE</div>
      <button class="nav-item" :class="{ active: activeView === 'workspace' }" type="button" @click="showWorkspace">
        <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
          <rect x="3" y="3" width="14" height="14" rx="3" stroke="currentColor" stroke-width="1.5"/>
          <path d="M6.5 7h7M6.5 10h7M6.5 13h4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        </svg>
        <span>Research workspace</span>
      </button>
      <button class="nav-item nav-muted" :class="{ active: activeView === 'history' }" type="button" @click="openHistory">
        <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
          <path d="M4 5.5h12M4 10h12M4 14.5h8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
          <circle cx="2.7" cy="5.5" r=".7" fill="currentColor"/>
          <circle cx="2.7" cy="10" r=".7" fill="currentColor"/>
          <circle cx="2.7" cy="14.5" r=".7" fill="currentColor"/>
        </svg>
        <span>Run history</span>
        <span v-if="historyRuns.length" class="history-count">{{ historyRuns.length }}</span>
      </button>

      <div class="sidebar-bottom">
        <div class="engine-card">
          <div class="engine-topline">
            <span class="engine-dot"></span>
            <span>RESEARCH ENGINE</span>
          </div>
          <strong>Multi-agent orchestration</strong>
          <p>LangGraph · Evidence verification · Citation review</p>
        </div>
        <div class="api-status">
          <span class="status-dot" :class="apiStatus"></span>
          <span v-if="apiStatus === 'checking'">Checking API connection</span>
          <span v-else-if="apiStatus === 'online'">API connected</span>
          <span v-else>API unavailable</span>
        </div>
        <div class="sidebar-footer">BUILT FOR EVIDENCE, NOT GUESSWORK</div>
      </div>
    </aside>

    <nav class="mobile-nav" aria-label="Primary navigation">
      <button
        class="mobile-nav-item"
        :class="{ active: activeView === 'workspace' }"
        type="button"
        :aria-current="activeView === 'workspace' ? 'page' : undefined"
        @click="showWorkspace"
      >
        <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
          <rect x="3" y="3" width="14" height="14" rx="3" stroke="currentColor" stroke-width="1.5"/>
          <path d="M6.5 7h7M6.5 10h7M6.5 13h4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        </svg>
        <span>Workspace</span>
      </button>
      <button
        class="mobile-nav-item"
        :class="{ active: activeView === 'history' }"
        type="button"
        :aria-current="activeView === 'history' ? 'page' : undefined"
        @click="openHistory"
      >
        <svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
          <path d="M4 5.5h12M4 10h12M4 14.5h8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
          <circle cx="2.7" cy="5.5" r=".7" fill="currentColor"/>
          <circle cx="2.7" cy="10" r=".7" fill="currentColor"/>
          <circle cx="2.7" cy="14.5" r=".7" fill="currentColor"/>
        </svg>
        <span>Run history</span>
        <span v-if="historyRuns.length" class="mobile-history-count">{{ historyRuns.length }}</span>
      </button>
    </nav>

    <main class="main-panel">
      <header class="topbar">
        <div class="breadcrumb">
          <span>Workspace</span>
          <span class="breadcrumb-divider">/</span>
          <strong>New research</strong>
        </div>
        <div class="topbar-right">
          <span class="runtime-chip"><span class="runtime-chip-dot"></span> Research environment</span>
          <button class="avatar auth-avatar" type="button" :title="authUser" @click="logout">G<span class="logout-label">Sign out</span></button>
        </div>
      </header>

      <div class="page-content">
        <template v-if="activeView === 'workspace'">
        <section class="intro-section">
          <div class="eyebrow"><span class="eyebrow-line"></span> EVIDENCE-GROUNDED INTELLIGENCE</div>
          <h1>Research beyond<br /><span>the first answer.</span></h1>
          <p class="intro-copy">
            Ask a complex question. Specialist agents investigate in parallel, examine the evidence,
            and bring their findings together in one traceable report.
          </p>
        </section>

        <section class="composer-card" aria-labelledby="composer-title">
          <div class="composer-heading">
            <div>
              <div class="section-kicker">START AN INVESTIGATION</div>
              <h2 id="composer-title">What would you like to understand?</h2>
            </div>
            <span class="privacy-note">
              <svg viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <path d="M8 1.7 13 3.5v3.7c0 3.1-2.1 5.3-5 7.1-2.9-1.8-5-4-5-7.1V3.5l5-1.8Z" stroke="currentColor" stroke-width="1.2"/>
                <path d="m5.8 7.8 1.4 1.4 3-3" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/>
              </svg>
              Evidence-led workflow
            </span>
          </div>

          <form @submit.prevent="submitResearch">
            <label class="sr-only" for="research-question">Research question</label>
            <textarea
              id="research-question"
              v-model="question"
              rows="4"
              maxlength="2000"
              :disabled="isRunning"
              placeholder="For example: How are multi-agent AI systems being evaluated for factual reliability, and which verification methods show the strongest evidence?"
            ></textarea>
            <div class="composer-footer">
              <span class="input-hint">
                <span class="hint-icon">↳</span>
                Be specific. Include a timeframe, comparison, or scope where useful.
              </span>
              <div class="submit-area">
                <span class="char-count">{{ question.trim().length }} / 2,000</span>
                <button class="primary-button" type="submit" :disabled="!canSubmit">
                  <span v-if="isRunning" class="button-spinner"></span>
                  <svg v-else viewBox="0 0 18 18" fill="none" aria-hidden="true">
                    <path d="M3 9h11M9 4l5 5-5 5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
                  </svg>
                  {{ isRunning ? "Researching…" : "Start research" }}
                </button>
              </div>
            </div>
          </form>
          <p v-if="question.trim().length > 0 && question.trim().length < 8" class="validation-hint">
            Enter at least 8 characters to start research.
          </p>
        </section>

        <section v-if="isRunning" class="running-card" aria-live="polite">
          <div class="running-indicator"><span></span><span></span><span></span></div>
          <div>
            <strong>Your research is underway</strong>
            <p>{{ researchStage }}. This page checks for updates automatically and displays the report when the run completes.</p>
          </div>
        </section>

        <section v-if="activityEvents.length" class="activity-panel" aria-live="polite">
          <div class="activity-panel-heading">
            <div>
              <div class="section-kicker">{{ isRunning ? "LIVE RESEARCH ACTIVITY" : "RESEARCH ACTIVITY" }}</div>
              <h2>{{ isRunning ? "What the agents are finding" : "Investigation timeline" }}</h2>
            </div>
            <span class="activity-count">{{ activityEvents.length }} updates</span>
          </div>
          <ol class="activity-timeline">
            <li
              v-for="(event, index) in activityEvents"
              :key="event.event_id ?? index"
              class="activity-event"
              :class="'activity-' + event.type"
            >
              <span class="activity-marker" aria-hidden="true"></span>
              <div class="activity-event-body">
                <div class="activity-event-topline">
                  <strong>{{ event.title }}</strong>
                  <time>{{ formatDate(event.created_at) }}</time>
                </div>
                <p>{{ event.message }}</p>
                <div v-if="event.query" class="activity-query">
                  <span>SEARCH</span>
                  {{ event.query }}
                </div>
                <div v-if="event.facets?.length" class="activity-facet-list">
                  <div v-for="facet in event.facets" :key="facet.facet_id" class="activity-facet">
                    <strong>{{ facet.label }}</strong>
                    <small v-if="facet.objective">{{ facet.objective }}</small>
                  </div>
                </div>
                <div v-if="event.required_dimensions?.length" class="activity-dimension-list">
                  <span v-for="dimension in event.required_dimensions" :key="dimension">{{ dimension }}</span>
                </div>
                <div v-if="event.sources?.length" class="activity-source-list">
                  <a
                    v-for="(source, sourceIndex) in event.sources"
                    :key="source.source_id || source.url || sourceIndex"
                    :href="source.url || undefined"
                    target="_blank"
                    rel="noopener noreferrer"
                    class="activity-source"
                  >
                    <span v-if="source.source_id" class="activity-source-id">{{ source.source_id }}</span>
                    <span class="activity-source-detail">
                      <strong>{{ source.title || "Retrieved source" }}</strong>
                      <small v-if="source.published_date">{{ source.published_date }}</small>
                      <small v-if="source.excerpt">{{ source.excerpt }}</small>
                      <small v-if="source.relevance_score !== undefined && source.relevance_score !== null">
                        Relevance {{ Math.round(source.relevance_score * 100) }}%
                      </small>
                      <small v-if="source.facet_ids?.length">Research dimensions: {{ source.facet_ids.join(", ") }}</small>
                      <small v-if="source.retrieval_components">
                        Ranking signals:
                        <span v-for="(score, signal) in source.retrieval_components" :key="signal">
                          {{ signal }} {{ Math.round(score * 100) }}%
                        </span>
                      </small>
                    </span>
                    <span v-if="source.url" class="activity-open">↗</span>
                  </a>
                </div>
                <div v-if="event.preview" class="activity-preview">
                  <span>INTERIM FINDINGS</span>
                  <div class="markdown-content" v-html="renderContent(event.preview)"></div>
                </div>
                <div v-if="event.claims?.length" class="activity-claim-list">
                  <div v-for="(claim, claimIndex) in event.claims" :key="claim.claim_id || claimIndex">
                    <span v-if="claim.claim_id">{{ claim.claim_id }}</span>
                    {{ claim.claim }}
                  </div>
                </div>
                <div v-if="event.facet_coverage?.length" class="activity-coverage-list">
                  <div v-for="facet in event.facet_coverage" :key="facet.facet_id" class="activity-coverage-item">
                    <span :class="facet.status === 'covered' ? 'coverage-covered' : 'coverage-missing'">
                      {{ facet.status === "covered" ? "✓" : "!" }}
                    </span>
                    <span>{{ facet.label }}</span>
                    <small>{{ facet.source_count }} sources</small>
                  </div>
                </div>
                <div v-if="event.status" class="activity-status">
                  <span :class="'status-' + event.status">{{ event.status.replaceAll("_", " ") }}</span>
                  <small v-if="event.confidence !== undefined && event.confidence !== null">
                    {{ Math.round(event.confidence * 100) }}% verifier confidence
                  </small>
                </div>
                <div v-if="event.issues?.length" class="activity-issues">
                  <span v-for="(issue, issueIndex) in event.issues" :key="issueIndex">{{ issue }}</span>
                </div>
              </div>
            </li>
          </ol>
          <p v-if="isRunning" class="activity-live-note">
            New searches, sources and verification updates appear here as the agents complete them.
          </p>
        </section>

        <section v-if="errorMessage" class="error-card" role="alert">
          <span class="error-icon">!</span>
          <div>
            <strong>We couldn't complete the research run</strong>
            <p>{{ errorMessage }}</p>
          </div>
          <button class="text-button" type="button" @click="submitResearch">Try again</button>
        </section>

        <section v-if="report" class="report-section" aria-labelledby="report-title">
          <div class="report-heading">
            <div>
              <div class="section-kicker">INVESTIGATION COMPLETE</div>
              <h2 id="report-title">Research report</h2>
              <p class="report-meta">
                <span v-if="report.run_id !== null">Run #{{ report.run_id }}</span>
                <span v-if="report.run_id !== null" class="meta-separator">·</span>
                {{ formatDate(report.created_at) }}
              </p>
            </div>
            <button class="secondary-button" type="button" @click="startNewResearch">
              <span>＋</span> New investigation
            </button>
          </div>

          <div class="stat-grid">
            <article class="stat-card">
              <span class="stat-label">SOURCES REVIEWED</span>
              <strong>{{ report.sources.length }}</strong>
              <span class="stat-foot">Retrieved evidence sources</span>
            </article>
            <article class="stat-card">
              <span class="stat-label">CLAIMS SUPPORTED</span>
              <strong>{{ supportedCount }}</strong>
              <span class="stat-foot">Of {{ report.claim_verifications.length }} verified claims</span>
            </article>
            <article class="stat-card">
              <span class="stat-label">NEED MORE EVIDENCE</span>
              <strong>{{ unresolvedCount }}</strong>
              <span class="stat-foot">Uncertain or insufficient evidence</span>
            </article>
            <article class="stat-card">
              <span class="stat-label">RESEARCH ROUNDS</span>
              <strong>{{ report.research_rounds }}</strong>
              <span class="stat-foot">Targeted follow-up cycles</span>
            </article>
          </div>

          <div class="report-layout">
            <div class="report-main-column">
              <article class="content-card answer-card">
                <div class="card-title-row">
                  <div>
                    <div class="section-kicker">SYNTHESISED FINDINGS</div>
                    <h3>Research summary</h3>
                  </div>
                  <span class="report-mark">REPORT</span>
                </div>
                <div class="question-echo">{{ report.question }}</div>
                <div v-if="report.research_brief" class="research-brief-summary">
                  <strong>Research objective</strong>
                  <p>{{ report.research_brief.objective }}</p>
                  <div v-if="report.facet_coverage?.length" class="report-facet-coverage">
                    <div v-for="facet in report.facet_coverage" :key="facet.facet_id" class="report-facet-chip">
                      <span :class="facet.status === 'covered' ? 'coverage-covered' : 'coverage-missing'">
                        {{ facet.status === "covered" ? "✓" : "!" }}
                      </span>
                      {{ facet.label }}
                      <small>{{ facet.source_count }}</small>
                    </div>
                  </div>
                </div>
                <div class="answer-text markdown-content" v-html="renderContent(report.answer)"></div>
              </article>

              <article class="content-card verification-card">
                <div class="card-title-row">
                  <div>
                    <div class="section-kicker">CLAIM-LEVEL REVIEW</div>
                    <h3>Evidence verification</h3>
                  </div>
                  <span class="count-pill">{{ report.claim_verifications.length }} claims</span>
                </div>

                <div v-if="report.claim_verifications.length === 0" class="empty-inline">
                  No atomic claim-verification records were returned for this report.
                </div>
                <div v-else class="claim-list">
                  <div v-for="claim in report.claim_verifications" :key="claim.claim_id" class="claim-item">
                    <div class="claim-topline">
                      <span class="claim-id">{{ claim.claim_id }}</span>
                      <span class="claim-status" :class="claim.status">{{ statusLabel(claim.status) }}</span>
                    </div>
                    <p class="claim-text">{{ claim.claim }}</p>
                    <div class="claim-confidence">
                      <span>Verifier confidence</span>
                      <strong>{{ formatPercent(claim.confidence) }}</strong>
                    </div>
                    <div class="confidence-track">
                      <span :style="{ width: formatPercent(claim.confidence) }"></span>
                    </div>
                    <div v-if="claim.reasoning" class="claim-reasoning markdown-content" v-html="renderContent(claim.reasoning)"></div>
                    <div v-if="claim.supporting_evidence.length" class="evidence-snippets">
                      <div class="evidence-label positive">SUPPORTING EVIDENCE</div>
                      <blockquote v-for="(evidence, index) in claim.supporting_evidence" :key="'s-' + claim.claim_id + '-' + index">
                        “{{ evidence.quote }}”
                        <small>{{ evidence.source_id }}<span v-if="evidence.explanation"> · {{ evidence.explanation }}</span></small>
                      </blockquote>
                    </div>
                    <div v-if="claim.contradicting_evidence.length" class="evidence-snippets">
                      <div class="evidence-label negative">CONTRADICTING EVIDENCE</div>
                      <blockquote v-for="(evidence, index) in claim.contradicting_evidence" :key="'c-' + claim.claim_id + '-' + index">
                        “{{ evidence.quote }}”
                        <small>{{ evidence.source_id }}<span v-if="evidence.explanation"> · {{ evidence.explanation }}</span></small>
                      </blockquote>
                    </div>
                    <p v-if="claim.span_warnings.length" class="claim-warning">
                      {{ claim.span_warnings.join(" ") }}
                    </p>
                  </div>
                </div>
              </article>
            </div>

            <div class="report-side-column">
              <article class="content-card review-card">
                <div class="section-kicker">REPORT REVIEWER</div>
                <h3>Quality assessment</h3>
                <div class="review-status" :class="report.report_review.status">
                  <span class="status-ring"></span>
                  {{ report.report_review.status === "reviewed" ? "Review completed" : report.report_review.status === "failed" ? "Review failed" : "Review not run" }}
                </div>
                <div v-if="report.report_review.status === 'reviewed'" class="review-score">
                  <strong>{{ formatReviewScore(report.report_review.overall_score) }}</strong>
                  <span>Overall review score</span>
                </div>
                <div class="review-metrics">
                  <div>
                    <span>Completeness</span>
                    <strong>{{ formatReviewScore(report.report_review.completeness_score) }}</strong>
                  </div>
                  <div>
                    <span>Analytical depth</span>
                    <strong>{{ formatReviewScore(report.report_review.analytical_depth_score) }}</strong>
                  </div>
                  <div>
                    <span>Citation quality</span>
                    <strong>{{ formatReviewScore(report.report_review.citation_quality_score) }}</strong>
                  </div>
                </div>
                <div v-if="report.report_review.ready_for_publication !== null" class="publication-state" :class="{ ready: report.report_review.ready_for_publication }">
                  <span>{{ report.report_review.ready_for_publication ? "✓" : "!" }}</span>
                  {{ report.report_review.ready_for_publication ? "Marked ready for publication" : "Not marked ready for publication" }}
                </div>
                <div v-if="report.report_review.rationale" class="review-rationale markdown-content" v-html="renderContent(report.report_review.rationale)"></div>
                <div v-if="report.report_review.issues.length" class="review-list">
                  <strong>Issues to consider</strong>
                  <ul><li v-for="(issue, index) in report.report_review.issues" :key="index">{{ issue }}</li></ul>
                </div>
                <div v-if="report.report_review.strengths.length" class="review-list strengths">
                  <strong>Strengths</strong>
                  <ul><li v-for="(strength, index) in report.report_review.strengths" :key="index">{{ strength }}</li></ul>
                </div>
              </article>

              <article class="content-card sources-card">
                <div class="card-title-row">
                  <div>
                    <div class="section-kicker">RETRIEVED MATERIAL</div>
                    <h3>Sources</h3>
                  </div>
                  <span class="count-pill">{{ report.sources.length }}</span>
                </div>
                <div v-if="report.sources.length === 0" class="empty-inline">No sources were returned.</div>
                <a
                  v-for="source in report.sources"
                  :key="source.id"
                  class="source-item"
                  :href="source.url"
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  <div class="source-heading">
                    <span class="source-id">{{ source.id }}</span>
                    <span v-if="source.published_date" class="source-date">{{ source.published_date }}</span>
                  </div>
                  <strong>{{ source.title }}</strong>
                  <p>{{ source.retrieved_excerpt || "No excerpt was returned for this source." }}</p>
                  <span class="source-link">Open source <span>↗</span></span>
                </a>
              </article>

              <article v-if="report.query_plan.length" class="content-card plan-card">
                <div class="section-kicker">RESEARCH PLAN</div>
                <h3>Search directions</h3>
                <ol>
                  <li v-for="(query, index) in report.query_plan" :key="index">{{ query }}</li>
                </ol>
              </article>
            </div>
          </div>

          <article v-if="report.limitations.length" class="limitations-card">
            <div class="limitations-icon">i</div>
            <div>
              <strong>Limitations and caveats</strong>
              <ul><li v-for="(limitation, index) in report.limitations" :key="index">{{ limitation }}</li></ul>
            </div>
          </article>
          <div class="report-disclaimer">
            Verification statuses, confidence values, and reviewer scores are model assessments.
            They are not calibrated probabilities or guarantees of factual correctness.
          </div>
        </section>

        <section v-else-if="!isRunning && !errorMessage" class="empty-state">
          <div class="empty-illustration" aria-hidden="true">
            <div class="orbit orbit-one"></div>
            <div class="orbit orbit-two"></div>
            <div class="orbit-core">
              <svg viewBox="0 0 40 40" fill="none">
                <circle cx="20" cy="20" r="12" stroke="currentColor" stroke-width="1.5"/>
                <path d="M20 3v7M20 30v7M3 20h7M30 20h7M8 8l5 5m14 14 5 5m0-24-5 5M13 27l-5 5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
                <circle cx="20" cy="20" r="3" fill="currentColor"/>
              </svg>
            </div>
          </div>
          <div class="section-kicker">A BETTER WAY TO INVESTIGATE</div>
          <h2>From open question to<br />auditable evidence.</h2>
          <p>
            Your report will bring together the research plan, retrieved sources,
            claim-level checks, and reviewer assessment in one place.
          </p>
          <div class="capability-row">
            <span><i class="cap-dot"></i> Parallel research</span>
            <span><i class="cap-dot"></i> Source traceability</span>
            <span><i class="cap-dot"></i> Claim verification</span>
          </div>
        </section>
        </template>

        <section v-else class="history-view">
          <div class="history-heading">
            <div>
              <div class="section-kicker">YOUR RESEARCH LIBRARY</div>
              <h1>Run history</h1>
              <p>Reopen completed investigations, revisit their sources and review the activity timeline.</p>
            </div>
            <button class="secondary-button" type="button" @click="startNewResearch">
              <span>＋</span> New investigation
            </button>
          </div>

          <div v-if="historyLoading" class="history-state">
            <span class="button-spinner"></span>
            Loading your saved research…
          </div>
          <div v-else-if="historyError" class="history-error" role="alert">
            <strong>Could not load run history</strong>
            <p>{{ historyError }}</p>
            <button class="text-button" type="button" @click="openHistory">Try again</button>
          </div>
          <div v-else-if="historyRuns.length" class="history-list">
            <article v-for="run in historyRuns" :key="run.run_id" class="history-item">
              <div class="history-item-main">
                <div class="history-item-meta">
                  <span class="history-run-id">RUN #{{ run.run_id }}</span>
                  <time>{{ formatDate(run.created_at) }}</time>
                </div>
                <h2>{{ run.question }}</h2>
                <div class="history-item-stats">
                  <span>{{ run.source_count }} sources</span>
                  <span>{{ run.claim_count }} verified claims</span>
                  <span>{{ run.research_rounds }} follow-up rounds</span>
                </div>
              </div>
              <button
                class="history-open-button"
                type="button"
                :disabled="loadingRunId !== null"
                @click="openSavedRun(run)"
              >
                <span v-if="loadingRunId === run.run_id" class="button-spinner"></span>
                {{ loadingRunId === run.run_id ? "Opening…" : "Open report" }}
                <span v-if="loadingRunId !== run.run_id">↗</span>
              </button>
            </article>
          </div>
          <div v-else class="history-empty">
            <div class="section-kicker">NO SAVED RUNS YET</div>
            <h2>Your research reports will appear here.</h2>
            <p>Once an investigation is complete, it is saved to your account so you can return to it later.</p>
            <button class="primary-button" type="button" @click="startNewResearch">Start your first investigation</button>
          </div>
        </section>

        <footer class="page-footer">
          <span>Multi-Agent AI Researcher</span>
          <span>Built around evidence traceability</span>
        </footer>
      </div>
    </main>
  </div>
</template>
