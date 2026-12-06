/* ============================================================
   ARDA - RESEARCH PROJECTS
   - Start screen (like ChatGPT) with the input in the middle
   - Every question becomes a research project (saved in browser)
   - A simulated run goes through the 8 steps; when it finishes,
     the results panel on the right opens by itself
   - Recent Research list: open, rename, delete
   When the backend is ready, only startRun() needs to change.
   ============================================================ */

const PROJECTS_KEY = "arda-projects";
const PROJECTS_SEEDED_KEY = "arda-projects-seeded";
const STEP_MS = 450;
const DEEP_STEP_MS = 1500;

const ARDA_API_BASE =
    window.ARDA_API_BASE ||
    "http://127.0.0.1:8000/api";
    
const RESEARCH_STEPS = [
    { label: "Literature<br>Search",  title: "Literature Search",           text: "Research papers relevant to the topic have been identified.",       icon: "⌕" },
    { label: "Evidence<br>Retrieval", title: "Evidence Retrieval (RAG)",    text: "Relevant research evidence has been retrieved from the literature.", icon: "▤" },
    { label: "Evidence<br>Analysis",  title: "Evidence Analysis",           text: "Findings from the retrieved literature were analyzed and compared.", icon: "◈" },
    { label: "Research<br>Gap",       title: "Research Gap",                text: "Candidate research gaps were identified from the analyzed evidence.", icon: "◇" },
    { label: "Hypothesis",            title: "Hypothesis",                  text: "A testable hypothesis was formulated.",                              icon: "💡" },
    { label: "Experiment",            title: "Experiment",                  text: "The approaches were evaluated on the same dataset and conditions.",  icon: "▱" },
    { label: "Results &<br>Evaluation", title: "Results & Evaluation",      text: "Metrics were computed and compared across the approaches.",          icon: "▰" },
    { label: "Final Report",          title: "Final Report",                text: "The research report is ready.",                                      icon: "□" }
];

let ARDA_PROJECTS = [];
let activeProjectId = null;
let panelOpen = false;
let currentTab = "papers";
let editingDetails = false;
let runTimer = null;
let runProject = null;
let menuProjectId = null;
let currentView = "chat";


/* ---------------- helpers ---------------- */

function attrText(text) {

    return String(text)
        .replace(/&/g, "&amp;")
        .replace(/"/g, "&quot;")
        .replace(/</g, "&lt;");

}

function refreshPage() {

    if (typeof renderView === "function") {

        renderView(true);

    }

}

function takePending() {

    return typeof takePendingAttachments === "function" ? takePendingAttachments() : [];

}

function currentOptions() {

    const toggle = document.getElementById("deepResearchToggle");

    const web = document.getElementById("webSearchBtn");

    return {
        deep: toggle ? toggle.checked : false,
        web: web ? web.classList.contains("active") : false
    };

}

function chipsHTML(files, options) {

    let html = "";

    (files || []).forEach(function (f) {

        html += '<span class="chip">' + (f.kind === "pdf" ? "PDF" : "DATA") + " · " + escapeHTML(f.name) + "</span>";

    });

    if (options && options.deep) { html += '<span class="chip">Deep Research</span>'; }

    if (options && options.web) { html += '<span class="chip">Web Search</span>'; }

    return html ? '<div class="chip-row">' + html + "</div>" : "";

}

function getActive() {

    return ARDA_PROJECTS.find(function (p) { return p.id === activeProjectId; }) || null;

}

function timeOf(iso) {

    return new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });

}

function formatDate(iso) {

    const date = new Date(iso);

    if (date.toDateString() === new Date().toDateString()) {

        return "Today, " + timeOf(iso);

    }

    return date.toLocaleDateString(
        document.documentElement.lang || "en",
        { month: "short", day: "numeric", year: "numeric" }
    );

}

function shortTitle(question) {

    let text = question.replace(/\s+/g, " ").trim().replace(/[.?!:;,]+$/, "");

    if (text.length > 44) {

        text = text.slice(0, 44);

        const space = text.lastIndexOf(" ");

        if (space > 20) {

            text = text.slice(0, space);

        }

        text += "…";

    }

    return text.charAt(0).toUpperCase() + text.slice(1);

}


/* ---------------- data ---------------- */

function makeResult(topic, _isMain) {

    return {
        papers: [],
        evidence: [],
        experiments: [],
        gaps: [],
        candidates: [],
        selectedCandidate: null,
        hypothesis: "",
        fullMarkdown: "",
        report: {
            title: "ARDA Research Report — " + topic,
            summary: "",
            problem: "",
            literature: "",
            gap: "",
            experiment: "No computational experiment was executed for this research run.",
            conclusion: ""
        }
    };

}

function makeProject(question, title, createdAt, done, isMain) {

    return {
        id: "p" + Date.now() + Math.floor(Math.random() * 1000),
        title: title,
        question: question,
        createdAt: createdAt,
        status: done ? "done" : "running",
        step: done ? RESEARCH_STEPS.length : 0,
        details: {
            topic: isMain ? ARDA_DATA.research.topic : title,
            domain: isMain ? ARDA_DATA.research.domain : "General research",
            objective: isMain ? ARDA_DATA.research.objective : question,
            constraints: ARDA_DATA.research.constraints
        },
        followups: [],
        files: [],
        options: { deep: false, web: false },
        result: makeResult(title, isMain)
    };

}

function seedProjects() {

    const samples = [
        ["RAG Embedding Performance", new Date().toISOString(), true,
            "Investigate whether different embedding models affect RAG retrieval performance. " +
            "Compare at least 3 embedding models and provide experimental results."],
        ["LLM for Healthcare QA", "2025-03-12T09:00:00", false, ""],
        ["Agentic AI for Automation", "2025-03-08T09:00:00", false, ""],
        ["Fairness in NLP Models", "2025-03-05T09:00:00", false, ""],
        ["Multimodal Retrieval Study", "2025-03-01T09:00:00", false, ""]
    ];

    return samples.map(function (s, index) {

        const question = s[3] || "Investigate: " + s[0] + ".";

        const project = makeProject(question, s[0], s[1], true, s[2]);

        project.id = "seed" + index;

        return project;

    });

}

function loadProjects() {

    let projects = null;

    try {

        projects = JSON.parse(localStorage.getItem(PROJECTS_KEY));

        if (!projects && !localStorage.getItem(PROJECTS_SEEDED_KEY)) {

            projects = seedProjects();

            localStorage.setItem(PROJECTS_SEEDED_KEY, "1");

        }

    }
    catch (error) {

        projects = null;

    }

    ARDA_PROJECTS = Array.isArray(projects) ? projects : [];

    // a run cannot continue after a refresh, so finish it
    ARDA_PROJECTS.forEach(function (p) {

        if (p.status === "running") {

            p.status = "done";

            p.step = RESEARCH_STEPS.length;

        }

    });

    saveProjects();

}

function saveProjects() {

    try {

        localStorage.setItem(PROJECTS_KEY, JSON.stringify(ARDA_PROJECTS));

    }
    catch (error) {

        console.log("Could not save research.");

    }

}


/* ---------------- running a research ---------------- */

function stopRun() {

    if (runTimer) {

        clearInterval(runTimer);

        runTimer = null;

    }

    if (runProject && runProject.status === "running") {

        runProject.status = "done";

        runProject.step = RESEARCH_STEPS.length;

    }

    runProject = null;

}

function paperTargetUrl(paper) {

    if (!paper) { return ""; }

    if (paper.url) { return paper.url; }

    if (paper.doi) {

        const cleanDoi = String(paper.doi)
            .replace(/^https?:\/\/doi\.org\//i, "")
            .replace(/^doi:/i, "")
            .trim();

        if (cleanDoi) {

            return "https://doi.org/" + cleanDoi;

        }

    }

    return "";

}

function reconstructOpenAlexAbstract(invertedIndex) {

    if (!invertedIndex || typeof invertedIndex !== "object") { return ""; }

    const words = [];

    Object.keys(invertedIndex).forEach(function (word) {

        const positions = invertedIndex[word];

        if (Array.isArray(positions)) {

            positions.forEach(function (pos) {

                if (typeof pos === "number") { words[pos] = word; }

            });

        }

    });

    return words.filter(Boolean).join(" ").trim();

}

function formatPaperDescription(paper) {

    const parts = [];

    if (paper.source) { parts.push(String(paper.source).toUpperCase()); }

    if (paper.publication_year) { parts.push(String(paper.publication_year)); }

    if (paper.venue) { parts.push(paper.venue); }

    if (Array.isArray(paper.keywords) && paper.keywords.length) {

        parts.push(paper.keywords.slice(0, 2).join(" · "));

    }

    return parts.join(" · ") || paper.description || "Research Paper";

}

async function fetchOpenAlexPapers(query, limit) {

    const url = "https://api.openalex.org/works?search=" +
        encodeURIComponent(query) +
        "&per-page=" + (limit || 6) +
        "&select=id,doi,title,authorships,abstract_inverted_index,publication_year,primary_location,concepts,open_access";

    const resp = await fetch(url);

    if (!resp.ok) { throw new Error("OpenAlex HTTP " + resp.status); }

    const data = await resp.json();

    return (data.results || []).map(function (item) {

        const oaUrl = item.open_access && item.open_access.oa_url ? item.open_access.oa_url : "";
        const landingUrl = item.primary_location && item.primary_location.landing_page_url ? item.primary_location.landing_page_url : "";
        const doi = item.doi || "";
        const venue = item.primary_location && item.primary_location.source ? (item.primary_location.source.display_name || "") : "";
        const keywords = (item.concepts || []).slice(0, 3).map(function (c) { return c.display_name; }).filter(Boolean);
        const abstractText = reconstructOpenAlexAbstract(item.abstract_inverted_index);

        return {
            title: item.title || "Untitled Paper",
            description: "",
            abstract: abstractText,
            publication_year: item.publication_year || null,
            venue: venue,
            url: oaUrl || landingUrl || doi || item.id || "",
            doi: doi,
            source: "openalex",
            keywords: keywords
        };

    }).map(function (p) {

        p.description = formatPaperDescription(p);
        return p;

    });

}

async function fetchArxivPapers(query, limit) {

    const terms = query.match(/[a-zA-Z0-9\-]+/g) || [query];
    const searchQuery = terms.slice(0, 8).map(function (t) { return "all:" + t; }).join(" AND ");
    const url = "https://export.arxiv.org/api/query?search_query=" +
        encodeURIComponent(searchQuery) +
        "&start=0&max_results=" + (limit || 5) +
        "&sortBy=relevance&sortOrder=descending";

    const resp = await fetch(url);

    if (!resp.ok) { throw new Error("arXiv HTTP " + resp.status); }

    const xmlText = await resp.text();
    const doc = new DOMParser().parseFromString(xmlText, "application/xml");
    const entries = Array.from(doc.getElementsByTagName("entry"));

    return entries.map(function (entry) {

        const titleEl = entry.getElementsByTagName("title")[0];
        const summaryEl = entry.getElementsByTagName("summary")[0];
        const idEl = entry.getElementsByTagName("id")[0];
        const pubEl = entry.getElementsByTagName("published")[0];
        const links = Array.from(entry.getElementsByTagName("link"));
        const pdfLink = links.find(function (l) { return l.getAttribute("title") === "pdf"; });
        const rawUrl = idEl ? idEl.textContent.trim() : "";
        const pdfUrl = pdfLink ? pdfLink.getAttribute("href") : "";
        const pubText = pubEl ? pubEl.textContent.trim() : "";
        const year = pubText.length >= 4 ? parseInt(pubText.slice(0, 4), 10) : null;
        const cats = Array.from(entry.getElementsByTagName("category"))
            .map(function (c) { return c.getAttribute("term"); })
            .filter(Boolean)
            .slice(0, 2);

        const paper = {
            title: titleEl ? titleEl.textContent.replace(/\s+/g, " ").trim() : "Untitled Preprint",
            description: "",
            abstract: summaryEl ? summaryEl.textContent.replace(/\s+/g, " ").trim() : "",
            publication_year: isNaN(year) ? null : year,
            venue: "arXiv",
            url: pdfUrl || rawUrl,
            doi: "",
            source: "arxiv",
            keywords: cats
        };

        paper.description = formatPaperDescription(paper);
        return paper;

    });

}

async function fetchDirectLiterature(query, isDeep) {

    const queries = isDeep
        ? [query, query + " systematic review", query + " methods benchmark"]
        : [query];

    const oaLimit = isDeep ? 6 : 5;
    const axLimit = isDeep ? 5 : 4;

    const tasks = [];
    queries.forEach(function (q) {
        tasks.push(fetchOpenAlexPapers(q, oaLimit));
        tasks.push(fetchArxivPapers(q, axLimit));
    });

    const results = await Promise.allSettled(tasks);

    const papers = [];
    const seen = new Set();

    results.forEach(function (res) {

        if (res.status !== "fulfilled" || !Array.isArray(res.value)) { return; }

        res.value.forEach(function (p) {

            const key = (p.title || "").toLowerCase().replace(/[^a-z0-9]/g, "");

            if (!key || seen.has(key)) { return; }

            seen.add(key);
            papers.push(p);

        });

    });

    return papers.slice(0, isDeep ? 15 : 8);

}

function applyBackendStateToResult(project, state) {

    const rawPapers = Array.isArray(state.literature_papers) ? state.literature_papers : [];

    if (rawPapers.length) {

        project.result.papers = rawPapers.map(function (p) {

            const mapped = {
                title: p.title || "Untitled Paper",
                description: "",
                abstract: p.abstract || "",
                publication_year: p.publication_year || null,
                venue: p.venue || "",
                url: paperTargetUrl(p),
                doi: p.doi || "",
                source: p.source || "",
                keywords: Array.isArray(p.keywords) ? p.keywords : []
            };

            mapped.description = formatPaperDescription(mapped);
            return mapped;

        });

    }

    const rawEvidence = Array.isArray(state.retrieved_evidence) ? state.retrieved_evidence : [];

    if (rawEvidence.length) {

        project.result.evidence = rawEvidence.map(function (ev, idx) {

            return {
                title: ev.paper_title || ("Evidence " + String(idx + 1).padStart(2, "0")),
                text: ev.text || ""
            };

        });

    } else if (rawPapers.length) {

        project.result.evidence = rawPapers
            .filter(function (p) { return !!p.abstract; })
            .slice(0, 4)
            .map(function (p, idx) {

                return {
                    title: p.title || ("Evidence " + String(idx + 1).padStart(2, "0")),
                    text: p.abstract
                };

            });

    }

    if (state.selected_hypothesis && state.selected_hypothesis.statement) {

        project.result.hypothesis = state.selected_hypothesis.statement;

    } else if (Array.isArray(state.hypotheses) && state.hypotheses.length && state.hypotheses[0].statement) {

        project.result.hypothesis = state.hypotheses[0].statement;

    }

    project.result.gaps = Array.isArray(state.candidate_gaps) ? state.candidate_gaps : [];
    project.result.candidates = Array.isArray(state.candidate_directions) ? state.candidate_directions : [];
    project.result.selectedCandidate = state.selected_candidate || null;

    project.result.report.problem = state.objective || state.research_query || project.question;

    if (state.research_landscape) {

        project.result.report.literature = state.research_landscape;

    }

    if (state.selected_gap && state.selected_gap.description) {

        project.result.report.gap = state.selected_gap.description;

    } else if (project.result.gaps.length) {

        project.result.report.gap = project.result.gaps[0].description || project.result.gaps[0].title || "";

    }

    // Only populate experiments if real executed metrics exist; never fabricate metrics.
    project.result.experiments = [];
    const expRes = state.experiment_result;
    if (expRes && state.validation_mode === "executed" && (expRes.baseline_results || expRes.proposed_results || expRes.metrics)) {
        const rows = [];
        if (expRes.baseline_results && typeof expRes.baseline_results === "object") {
            rows.push({ label: "Baseline", metrics: expRes.baseline_results });
        }
        if (expRes.proposed_results && typeof expRes.proposed_results === "object") {
            rows.push({ label: "Proposed", metrics: expRes.proposed_results });
        }
        if (!rows.length && expRes.metrics && typeof expRes.metrics === "object") {
            rows.push({ label: "Executed", metrics: expRes.metrics });
        }
        project.result.experiments = rows;
    }

    const expPlan = state.experiment_plan;
    if (expPlan && typeof expPlan === "object") {
        project.result.report.experiment =
            (state.validation_mode === "executed" ? "Executed Validation: " : "Proposed Validation Methodology: ") +
            (expPlan.methodology || expPlan.experiment_name || expPlan.objective || "");
    } else {
        project.result.report.experiment =
            "No computational experiment was executed because a suitable domain-specific dataset and validated experimental protocol were not available for this research run.";
    }

    if (state.evaluation && state.evaluation.conclusion) {

        project.result.report.conclusion = state.evaluation.conclusion;

    }

    if (state.final_report) {

        project.result.fullMarkdown = state.final_report;
        project.result.report.summary = state.final_report.slice(0, 600);

    }

    if (state.run_id) {

        project.runId = state.run_id;

    }

}

function applyDirectPapersToResult(project, papers, isDeep) {

    if (!papers.length) { return; }

    project.result.papers = papers;

    const evidenceLimit = isDeep ? 8 : 4;
    const withAbstracts = papers.filter(function (p) { return !!p.abstract; }).slice(0, evidenceLimit);

    if (withAbstracts.length) {

        project.result.evidence = withAbstracts.map(function (p) {

            return {
                title: p.title,
                text: p.abstract
            };

        });

    }

    const modeLabel = isDeep ? "Deep Research (multi-angle)" : "Quick Search";
    project.result.report.literature =
        modeLabel + ": retrieved " + papers.length + " live papers for “" + project.question +
        "” from OpenAlex and arXiv.";

    if (isDeep && withAbstracts.length) {

        const years = papers.map(function (p) { return p.publication_year; }).filter(Boolean);
        const yearSpan = years.length ? (Math.min.apply(null, years) + "–" + Math.max.apply(null, years)) : "recent years";

        project.result.report.gap =
            "Across " + papers.length + " retrieved papers (" + yearSpan + "), connect to the ARDA backend for full Gemini-synthesized gap analysis and candidate ranking.";

        project.result.hypothesis =
            "Backend Gemini synthesis is required to generate domain-specific hypotheses for “" + project.title + "”.";

    }

}

function stepFromBackendStatus(st) {

    const completed = Array.isArray(st.completed_agents) ? st.completed_agents : [];
    const cur = st.current_agent || "";

    if (completed.indexOf("report_agent") !== -1) { return 8; }
    if (completed.indexOf("evaluation_agent") !== -1 || cur === "report_agent") { return 7; }
    if (completed.indexOf("experiment_agent") !== -1 || cur === "evaluation_agent") { return 6; }
    if (completed.indexOf("hypothesis_agent") !== -1 || cur === "experiment_agent") { return 5; }
    if (completed.indexOf("gap_agent") !== -1 || cur === "hypothesis_agent") { return 4; }
    if (completed.indexOf("analysis_agent") !== -1 || cur === "gap_agent") { return 3; }
    if (completed.indexOf("research_agent") !== -1 || cur === "analysis_agent") { return 1; }
    return 0;

}

async function runResearchPipeline(project) {

    const isDeep = !!(project.options && project.options.deep);
    const query = (project.details && project.details.topic) ? project.question || project.details.topic : project.title;
    const constraintsList = (project.details && project.details.constraints)
        ? String(project.details.constraints).split(",").map(function (s) { return s.trim(); }).filter(Boolean)
        : [];
    const startedAtMs = Date.now();

    try {

        const startResp = await fetch(ARDA_API_BASE + "/research", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                query: query,
                domain: (project.details && project.details.domain) || "",
                objective: (project.details && project.details.objective) || query,
                constraints: constraintsList,
                mode: isDeep ? "deep" : "quick",
                regional_focus: "India",
                run_async: true
            })
        });

        if (startResp.ok) {

            const startData = await startResp.json();

            if (startData && startData.run_id) {

                const runId = startData.run_id;
                project.runId = runId;

                // Poll real backend status until completed or failed
                while (ARDA_PROJECTS.indexOf(project) !== -1) {

                    await new Promise(function (resolve) { setTimeout(resolve, 1400); });

                    const statusResp = await fetch(ARDA_API_BASE + "/research/" + encodeURIComponent(runId) + "/status");
                    if (!statusResp.ok) { break; }

                    const st = await statusResp.json();
                    const logs = Array.isArray(st.progress_log) ? st.progress_log : [];
                    const latestMsg = logs.length ? logs[logs.length - 1].message : "";

                    project.liveStatus = {
                        elapsedSec: Math.round((Date.now() - startedAtMs) / 1000),
                        message: latestMsg,
                        queryCount: st.query_count || 0,
                        discoveredCount: st.discovered_count || 0,
                        uniqueCount: st.unique_count || 0,
                        selectedCount: st.selected_count || 0,
                        evidenceCount: st.evidence_count || 0,
                        gapCount: st.gap_count || 0,
                        candidateCount: st.candidate_count || 0,
                        selectedCandidate: st.selected_candidate || ""
                    };
                    project.step = Math.max(project.step || 0, stepFromBackendStatus(st));
                    if (activeProjectId === project.id) {
                        renderConversation();
                    }

                    if (st.status === "completed" || st.status === "failed") {
                        break;
                    }

                }

                const stateResp = await fetch(ARDA_API_BASE + "/research/" + encodeURIComponent(runId));

                if (stateResp.ok) {

                    const state = await stateResp.json();
                    applyBackendStateToResult(project, state);
                    project.step = RESEARCH_STEPS.length;
                    project.status = "done";
                    saveProjects();
                    return;

                }

            }

        }

    } catch (_backendErr) {
        // Backend is not reachable; fall back to direct OpenAlex + arXiv fetch.
    }

    try {

        const directPapers = await fetchDirectLiterature(query, isDeep);
        applyDirectPapersToResult(project, directPapers, isDeep);
        saveProjects();

    } catch (_directErr) {
        // Keep default fallback if offline.
    }

}

function startRun(project) {

    stopRun();

    runProject = project;

    project.status = "running";

    project.step = 0;

    project.liveStatus = null;

    saveProjects();

    renderAll();

    runResearchPipeline(project).finally(function () {

        if (ARDA_PROJECTS.indexOf(project) === -1) { return; }

        project.step = RESEARCH_STEPS.length;
        project.status = "done";
        runProject = null;
        saveProjects();

        if (activeProjectId === project.id) {
            panelOpen = true;
        }

        renderAll();
        refreshPage();
        notifyResearchDone();

    });

}

function createProjectFrom(question) {

    const project = makeProject(question, shortTitle(question), new Date().toISOString(), false, false);

    project.files = takePending();

    project.options = currentOptions();

    currentView = "chat";

    ARDA_PROJECTS.unshift(project);

    activeProjectId = project.id;

    panelOpen = false;

    startRun(project);

}

function sendMessage(text) {

    const project = getActive();

    if (!project) {

        createProjectFrom(text);

        return;

    }

    project.followups.push({ from: "user", text: text, time: new Date().toISOString(), files: takePending() });

    saveProjects();

    renderConversation();

    setTimeout(function () {

        if (ARDA_PROJECTS.indexOf(project) === -1) {

            return;

        }

        project.followups.push({ from: "arda", text: ardaT("chat.reply"), time: new Date().toISOString() });

        saveProjects();

        if (activeProjectId === project.id) {

            renderConversation();

        }

    }, 700);

}


/* ---------------- opening / new / rename / delete ---------------- */

function openProject(id) {

    currentView = "chat";

    activeProjectId = id;

    const project = getActive();

    panelOpen = !!project && project.status === "done";

    editingDetails = false;

    renderAll();

}

function newResearch() {

    currentView = "chat";

    activeProjectId = null;

    panelOpen = false;

    renderAll();

    const input = document.querySelector(".chat-input");

    if (input) {

        input.value = "";

        input.focus();

    }

}

function renameProject(id) {

    const project = ARDA_PROJECTS.find(function (p) { return p.id === id; });

    if (!project) {

        return;

    }

    const name = prompt("Rename research", project.title);

    if (name === null || !name.trim()) {

        return;

    }

    project.title = name.trim().slice(0, 80);

    saveProjects();

    renderSidebar();

    refreshPage();

}

function deleteProject(id) {

    const project = ARDA_PROJECTS.find(function (p) { return p.id === id; });

    if (!project || !confirm("Delete “" + project.title + "”?")) {

        return;

    }

    if (runProject === project) {

        stopRun();

    }

    ARDA_PROJECTS = ARDA_PROJECTS.filter(function (p) { return p.id !== id; });

    if (activeProjectId === id) {

        activeProjectId = null;

        panelOpen = false;

    }

    saveProjects();

    renderAll();

    refreshPage();

    showToast(ardaT("proj.deleted"));

}

function clearAllProjects() {

    if (!confirm("Delete all research and chats saved in this browser?")) {

        return;

    }

    stopRun();

    ARDA_PROJECTS = [];

    activeProjectId = null;

    panelOpen = false;

    saveProjects();

    renderAll();

    refreshPage();

    showToast(ardaT("toast.cleared"));

}


/* ---------------- rendering ---------------- */

function renderAll() {

    renderSidebar();

    renderConversation();

    renderPanel();

    if (typeof renderView === "function") {

        renderView(false);

    }

    if (typeof applyProfile === "function") {

        applyProfile();

    }

}

function renderSidebar() {

    const list = document.getElementById("recentList");

    if (!list) {

        return;

    }

    if (!ARDA_PROJECTS.length) {

        list.innerHTML = '<p class="recent-empty">' + escapeHTML(ardaT("proj.empty")) + "</p>";

        return;

    }

    list.innerHTML = ARDA_PROJECTS.map(function (p) {

        const selected = p.id === activeProjectId;

        return `
            <div class="recent-item ${selected ? "selected" : ""}" data-id="${attrText(p.id)}">
                <div class="recent-icon">${selected ? "◯" : "▱"}</div>
                <div class="recent-info">
                    <strong>${escapeHTML(p.title)}${p.status === "running" ? '<span class="status-dot running"></span>' : ""}</strong>
                    <small>${escapeHTML(formatDate(p.createdAt))}</small>
                </div>
                <button type="button" class="recent-more" aria-label="Options">⋯</button>
            </div>`;

    }).join("");

}

function messageHTML(from, text, iso, files, options) {

    if (from === "user") {

        return `
            <div class="message user-message">
                <div class="message-avatar user-message-avatar" data-profile-initial>D</div>
                <div class="message-body">
                    <div class="message-meta"><strong>${escapeHTML(ardaT("msg.you"))}</strong><span>${timeOf(iso)}</span></div>
                    <p>${escapeHTML(text)}</p>
                    ${chipsHTML(files, options)}
                </div>
            </div>`;

    }

    return `
        <div class="message arda-message">
            <div class="message-avatar arda-message-avatar">A</div>
            <div class="message-body">
                <div class="message-meta"><strong>ARDA</strong><span>${timeOf(iso)}</span></div>
                <p>${escapeHTML(text)}</p>
            </div>
        </div>`;

}

function buildConversation(p) {

    let html = messageHTML("user", p.question, p.createdAt, p.files, p.options);

    html += messageHTML(
        "arda",
        "I'll investigate this systematically. Here's my research plan and real-time progress:",
        p.createdAt
    );


    // tracker
    html += '<div class="research-process">' +
        RESEARCH_STEPS.map(function (s, i) {

            const state =
                i < p.step ? "completed" :
                (i === p.step && p.status === "running" ? "current" : "");

            return `<div class="process-step ${state}">
                        <div class="step-circle">${state === "completed" ? "✓" : i + 1}</div>
                        <span>${s.label}</span>
                    </div>`;

        }).join('<div class="process-line"></div>') +
        "</div>";


    // finished summary (minimalistic view)
    if (p.step >= 5 && p.options && p.options.deep && p.result && p.result.hypothesis) {

        html += `
            <section class="hypothesis-card">
                <div class="generated-hypothesis">
                    <h4>Generated Hypothesis</h4>
                    <p>${escapeHTML(p.result.hypothesis)}</p>
                </div>
            </section>`;

    }

    if (p.status === "running" && p.step < RESEARCH_STEPS.length) {

        const modeTag = (p.options && p.options.deep) ? "Deep Research · " : "Quick Search · ";
        const ls = p.liveStatus;
        if (ls && ls.message) {
            const metrics = [];
            if (ls.queryCount) { metrics.push(ls.queryCount + " queries"); }
            if (ls.discoveredCount) { metrics.push(ls.discoveredCount + " discovered"); }
            if (ls.selectedCount) { metrics.push(ls.selectedCount + " selected"); }
            if (ls.gapCount) { metrics.push(ls.gapCount + " gaps"); }
            if (ls.candidateCount) { metrics.push(ls.candidateCount + " candidates"); }
            const metricStr = metrics.length ? " (" + metrics.join(" · ") + ")" : "";
            html += `<div class="run-status"><span class="run-dot"></span>
                     ${modeTag}${ls.elapsedSec || 0}s · <strong>${escapeHTML(ls.message)}</strong>${escapeHTML(metricStr)}</div>`;
        } else {
            html += `<div class="run-status"><span class="run-dot"></span>
                     ${modeTag}Step ${p.step + 1} of ${RESEARCH_STEPS.length}:
                     <strong>${escapeHTML(RESEARCH_STEPS[p.step].title)}</strong>…</div>`;
        }

    }

    if (p.status === "done") {

        const paperCount = (p.result && Array.isArray(p.result.papers)) ? p.result.papers.length : 0;
        const summaryText = (p.result && p.result.report && p.result.report.literature)
            ? p.result.report.literature
            : ("Found " + paperCount + " papers. Open the right panel to inspect papers, evidence, and the full report.");

        html += messageHTML(
            "arda",
            summaryText + " (" + paperCount + " papers ready in the Papers tab.)",
            p.createdAt
        );

    }

    (p.followups || []).forEach(function (m) {

        html += messageHTML(m.from, m.text, m.time, m.files);

    });

    return html;

}

function renderConversation() {

    const area = document.getElementById("conversation");

    const root = document.getElementById("researchArea");

    if (!area || !root) {

        return;

    }

    const p = getActive();

    root.classList.toggle("is-start", !p);

    if (!p) {

        area.innerHTML = "";

        return;

    }

    area.innerHTML = buildConversation(p);

    area.scrollTop = area.scrollHeight;

}


/* ---------------- right panel ---------------- */

function setPanel(open) {

    panelOpen = open;

    renderPanel();

}

function renderPanel() {

    const app = document.querySelector(".app");

    const p = getActive();

    if (!app) {

        return;

    }

    const open = !!p && panelOpen && currentView === "chat";

    app.classList.toggle("panel-closed", !open);

    if (open) {

        fillPanel(p);

    }

}

function fillPanel(p) {

    renderDetails(p);

    const completed = Math.min(p.step, RESEARCH_STEPS.length);

    const percent = Math.round(completed / RESEARCH_STEPS.length * 100);

    document.getElementById("progressPercent").textContent = percent + "%";

    document.getElementById("progressFill").style.width = percent + "%";

    document.getElementById("progressList").innerHTML = RESEARCH_STEPS.map(function (s, i) {

        const done = i < p.step;

        const current = !done && i === p.step && p.status === "running";

        return `<div class="progress-item ${done ? "completed" : current ? "current" : ""}">
                    <span class="progress-symbol">${done ? "✓" : current ? "•" : "○"}</span>
                    <span>${escapeHTML(s.title)}</span>
                    <small>${done ? "Completed" : current ? "Generating..." : "Pending"}</small>
                </div>`;

    }).join("");


    const number = document.getElementById("resultNumber");

    const caption = document.getElementById("resultCaption");

    if (p.step >= 7) {

        const best = p.result.experiments.slice().sort(function (a, b) {

            return parseFloat(b.recall10) - parseFloat(a.recall10);

        })[0];

        number.textContent = best.recall10;

        caption.textContent = "Best Recall@10 · " + best.model;

    }
    else {

        number.textContent = "—";

        caption.textContent = "Experiment pending";

    }

    renderTab();

}

function renderDetails(p) {

    const body = document.getElementById("detailsBody");

    const button = document.getElementById("detailsEdit");

    const fields = [
        ["Topic", "topic"],
        ["Domain", "domain"],
        ["Objective", "objective"],
        ["Constraints", "constraints"]
    ];

    let html = fields.map(function (f) {

        const value = p.details[f[1]];

        return editingDetails
            ? `<div class="detail-row"><span>${f[0]}</span>
               <input class="settings-input full" data-detail="${f[1]}" value="${attrText(value)}"></div>`
            : `<div class="detail-row"><span>${f[0]}</span><strong>${escapeHTML(value)}</strong></div>`;

    }).join("");

    const fileNames = (p.files || []).map(function (f) { return f.name; }).join(", ") || "None";

    const opts = p.options || {};

    const mode = [opts.deep ? "Deep Research" : "", opts.web ? "Web Search" : ""]
        .filter(Boolean).join(" · ") || "Standard";

    html += `<div class="detail-row"><span>Files</span><strong>${escapeHTML(fileNames)}</strong></div>
             <div class="detail-row"><span>Mode</span><strong>${escapeHTML(mode)}</strong></div>`;

    html += `<div class="detail-row"><span>Status</span>
             <span class="running-badge">${p.status === "done" ? "Completed" : "Running"}</span></div>`;

    body.innerHTML = html;

    button.textContent = editingDetails ? "✓ Save" : "✎ Edit";

}

function toggleEditDetails() {

    const p = getActive();

    if (!p) {

        return;

    }

    if (editingDetails) {

        document.querySelectorAll("[data-detail]").forEach(function (input) {

            const value = input.value.trim();

            if (value) {

                p.details[input.dataset.detail] = value;

            }

        });

        saveProjects();

        showToast(ardaT("toast.saved"));

    }

    editingDetails = !editingDetails;

    renderDetails(p);

}


/* ---------------- right panel tabs ---------------- */

function pendingTab(title) {

    return `<div class="empty-tab"><h3>${title}</h3>
            <p>This will appear when its research step finishes.</p></div>`;

}

function renderTab() {

    const p = getActive();

    const box = document.getElementById("tabContent");

    if (!p || !box) {

        return;

    }

    document.querySelectorAll(".tab").forEach(function (tab) {

        tab.classList.toggle("active", tab.dataset.tab === currentTab);

    });

    const r = p.result;

    if (currentTab === "papers") {

        box.innerHTML = p.step < 1 ? pendingTab("Papers") : `
            <div class="tab-heading"><h3>Research Papers</h3><p>Papers identified for this research.</p></div>
            ${r.papers.map(function (paper, idx) {
                const targetUrl = paperTargetUrl(paper);
                return `<div class="paper-item">
                    <div class="paper-icon">▤</div>
                    <div class="paper-info">
                        <strong>${escapeHTML(paper.title)}</strong>
                        <small>${escapeHTML(paper.description)}</small>
                    </div>
                    <button type="button" class="small-action" data-paper="${attrText(paper.title)}" data-paper-url="${attrText(targetUrl)}" data-paper-index="${idx}">View</button>
                </div>`;
            }).join("")}`;

    }
    else if (currentTab === "evidence") {

        box.innerHTML = p.step < 2 ? pendingTab("Evidence") : `
            <div class="tab-heading"><h3>Retrieved Evidence</h3><p>Evidence retrieved from the research literature.</p></div>
            ${r.evidence.map(function (item, i) {
                return `<div class="evidence-item">
                    <div class="evidence-number">${i + 1}</div>
                    <div><strong>${escapeHTML(item.title)}</strong><p>${escapeHTML(item.text)}</p></div>
                </div>`;
            }).join("")}`;

    }
    else if (currentTab === "experiments") {

        if (p.step < 6) {
            box.innerHTML = pendingTab("Experiments");
        } else if (Array.isArray(r.experiments) && r.experiments.length && r.experiments[0].metrics) {
            box.innerHTML = `
                <div class="tab-heading"><h3>Validation Results</h3><p>Actual metrics recorded from executed validation.</p></div>
                ${r.experiments.map(function (row) {
                    const entries = Object.keys(row.metrics || {}).map(function (k) {
                        return "<tr><td>" + escapeHTML(k) + "</td><td>" + escapeHTML(String(row.metrics[k])) + "</td></tr>";
                    }).join("");
                    return `<div class="report-section"><h4>${escapeHTML(row.label)}</h4>
                        <div class="experiment-table-wrapper"><table class="experiment-table">
                        <thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>${entries}</tbody>
                        </table></div></div>`;
                }).join("")}`;
        } else {
            box.innerHTML = `
                <div class="tab-heading"><h3>Validation Methodology</h3><p>No local computational experiment was executed for this run.</p></div>
                <div class="report-section"><p>${escapeHTML(r.report.experiment || "Proposed validation methodology is included in the final academic report.")}</p></div>`;
        }

    }
    else {

        if (p.step < 8) {
            box.innerHTML = pendingTab("Report");
        } else if (r.fullMarkdown) {
            const previewSections = r.fullMarkdown.split(/\n---\n/).slice(0, 10).map(function (sec) {
                const lines = sec.trim().split("\n");
                const heading = lines[0].replace(/^#+\s*/, "");
                const body = lines.slice(1).join("\n").trim();
                return `<div class="report-section"><h4>${escapeHTML(heading)}</h4><p style="white-space:pre-wrap;">${escapeHTML(body.slice(0, 900))}${body.length > 900 ? "…" : ""}</p></div>`;
            }).join("");
            box.innerHTML = `
                <div class="tab-heading">
                    <h3>${escapeHTML(r.report.title || "ARDA Research Report")}</h3>
                    <p>Authoritative report generated by the ARDA backend (${r.papers.length} papers).</p>
                </div>
                <div style="margin-bottom:14px;display:flex;gap:8px;flex-wrap:wrap;">
                    <button type="button" class="generate-report-btn" id="generateReport">Download Markdown (.md)</button>
                    <button type="button" class="generate-report-btn secondary" id="printReport">Download Academic PDF</button>
                </div>
                ${previewSections}`;
        } else {
            box.innerHTML = `
                <div class="tab-heading">
                    <h3>${escapeHTML(r.report.title)}</h3>
                    <p>${escapeHTML(r.report.summary)}</p>
                </div>
                ${[["1. Research Problem", r.report.problem], ["2. Literature Review", r.report.literature],
                   ["3. Research Gap", r.report.gap], ["4. Validation", r.report.experiment],
                   ["5. Conclusion", r.report.conclusion]].filter(function (s) { return !!s[1]; }).map(function (s) {
                    return `<div class="report-section"><h4>${s[0]}</h4><p>${escapeHTML(s[1])}</p></div>`;
                }).join("")}
                <button type="button" class="generate-report-btn" id="generateReport">Download Markdown (.md)</button>
                <button type="button" class="generate-report-btn secondary" id="printReport">Download Academic PDF</button>`;
        }

    }

}

function downloadReport(p) {

    const r = p.result;

    const text = (r && r.fullMarkdown) ? r.fullMarkdown : (
        "# " + p.title + "\n\n" +
        "**Topic:** " + p.details.topic + "\n" +
        "**Domain:** " + p.details.domain + "\n" +
        "**Objective:** " + p.details.objective + "\n\n" +
        "## Literature Overview\n" + (r.report.literature || "No literature summary available.") + "\n\n" +
        "## Research Gap\n" + (r.report.gap || "N/A") + "\n\n" +
        "## Validation\n" + (r.report.experiment || "N/A") + "\n"
    );

    const blob = new Blob([text], { type: "text/markdown" });

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;

    link.download = "arda-report-" + p.title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") + ".md";

    document.body.appendChild(link);

    link.click();

    link.remove();

    URL.revokeObjectURL(url);

}


function printReport(p) {

    if (p && p.runId) {

        window.open(ARDA_API_BASE + "/research/" + encodeURIComponent(p.runId) + "/pdf", "_blank", "noopener,noreferrer");
        return;

    }

    showToast("Start the ARDA backend server to generate and download the A4 academic PDF.");

}


/* ---------------- project menu (⋯) ---------------- */

function openProjectMenu(button, id) {

    const menu = document.getElementById("projectMenu");

    if (!menu) {

        return;

    }

    menuProjectId = id;

    menu.hidden = false;

    const rect = button.getBoundingClientRect();

    menu.style.top = (rect.bottom + 4) + "px";

    menu.style.left = Math.max(8, Math.min(rect.left, window.innerWidth - 170)) + "px";

}

function closeProjectMenu() {

    const menu = document.getElementById("projectMenu");

    if (menu) {

        menu.hidden = true;

    }

    menuProjectId = null;

}


/* ---------------- start-up ---------------- */

function initializeResearch() {

    loadProjects();

    activeProjectId = null;

    panelOpen = false;


    // chat box
    const textarea = document.querySelector(".chat-input");

    const sendButton = document.querySelector(".send-btn");

    function submit() {

        const text = textarea.value.trim();

        if (!text) {

            showToast(ardaT("chat.empty"));

            return;

        }

        textarea.value = "";

        sendMessage(text);

    }

    if (textarea && sendButton) {

        sendButton.addEventListener("click", submit);

        textarea.addEventListener("keydown", function (event) {

            if (event.key !== "Enter") {

                return;

            }

            const send = ARDA_SETTINGS.enterToSend
                ? !event.shiftKey
                : (event.ctrlKey || event.metaKey);

            if (send) {

                event.preventDefault();

                submit();

            }

        });

    }


    // new research
    const newButton = document.querySelector(".new-research-btn");

    if (newButton) {

        newButton.addEventListener("click", newResearch);

    }


    // recent list
    const list = document.getElementById("recentList");

    if (list) {

        list.addEventListener("click", function (event) {

            const item = event.target.closest(".recent-item");

            if (!item) {

                return;

            }

            if (event.target.closest(".recent-more")) {

                event.stopPropagation();

                openProjectMenu(event.target.closest(".recent-more"), item.dataset.id);

                return;

            }

            openProject(item.dataset.id);

        });

    }

    const menu = document.getElementById("projectMenu");

    if (menu) {

        menu.addEventListener("click", function (event) {

            const action = event.target.dataset.action;

            const id = menuProjectId;

            closeProjectMenu();

            if (action === "rename") { renameProject(id); }

            if (action === "delete") { deleteProject(id); }

        });

    }

    document.addEventListener("click", function (event) {

        if (!event.target.closest("#projectMenu") && !event.target.closest(".recent-more")) {

            closeProjectMenu();

        }

    });

    document.addEventListener("keydown", function (event) {

        if (event.key === "Escape") {

            closeProjectMenu();

        }

    });


    // right panel
    document.querySelectorAll(".tab").forEach(function (tab) {

        tab.addEventListener("click", function () {

            currentTab = tab.dataset.tab;

            renderTab();

        });

    });

    const editButton = document.getElementById("detailsEdit");

    if (editButton) {

        editButton.addEventListener("click", toggleEditDetails);

    }

    const toggle = document.getElementById("panelToggle");

    if (toggle) {

        toggle.addEventListener("click", function () {

            if (!getActive()) {

                showToast("Start a research first");

                return;

            }

            setPanel(!panelOpen);

        });

    }

    const viewResults = document.getElementById("viewResults");

    if (viewResults) {

        viewResults.addEventListener("click", function () {

            const p = getActive();

            if (!p) {

                return;

            }

            if (p.step < 6) {

                showToast("Experiment results are not ready yet");

                return;

            }

            currentTab = "experiments";

            renderTab();

            const tabs = document.querySelector(".research-tabs");

            if (tabs && tabs.scrollIntoView) {

                tabs.scrollIntoView({ behavior: "smooth", block: "start" });

            }

        });

    }

    const content = document.getElementById("tabContent");

    if (content) {

        content.addEventListener("click", function (event) {

            const paper = event.target.closest("[data-paper]");

            if (paper) {

                const url = paper.dataset.paperUrl;

                if (url) {

                    window.open(url, "_blank", "noopener,noreferrer");

                } else {

                    const active = getActive();
                    const idx = parseInt(paper.dataset.paperIndex, 10);
                    const pObj = (active && active.result && Array.isArray(active.result.papers) && !isNaN(idx))
                        ? active.result.papers[idx]
                        : null;
                    const details = (pObj && pObj.abstract) ? pObj.abstract : "No external URL or PDF link is available for this item.";

                    alert(paper.dataset.paper + "\n\n" + details);

                }

            }

            if (event.target.closest("#printReport")) {

                const current = getActive();

                if (current) {

                    printReport(current);

                }

            }

            if (event.target.closest("#generateReport")) {

                const p = getActive();

                if (p) {

                    downloadReport(p);

                    showToast(ardaT("toast.exported"));

                }

            }

        });

    }

    renderAll();

}
