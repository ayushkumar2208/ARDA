/* ============================================================
   ARDA - SIDEBAR PAGES AND DIALOGS
   Home, Library, Datasets, Experiments, Reports, Templates
   (Research Chat is the normal chat screen) + the Help dialog.
   All pages are built from your saved research and files.
   ============================================================ */

const TEMPLATES = [
    {
        title: "Compare embedding models for RAG",
        text: "Evaluate several embedding models on the same retrieval task.",
        prompt: "Investigate whether different embedding models affect RAG retrieval performance. Compare at least 3 embedding models and provide experimental results."
    },
    {
        title: "Literature survey on a topic",
        text: "Find and summarize the key papers and open problems.",
        prompt: "Run a literature survey on [your topic]. List the key papers, main findings and open research gaps."
    },
    {
        title: "Fairness evaluation of an NLP model",
        text: "Measure bias across groups and suggest mitigations.",
        prompt: "Evaluate fairness in [model name] across demographic groups. Report metrics and suggest mitigation methods."
    },
    {
        title: "Reproduce a paper's experiment",
        text: "Re-run a published experiment and compare the results.",
        prompt: "Reproduce the main experiment from [paper title] using open-source datasets and compare with the reported results."
    },
    {
        title: "Dataset quality analysis",
        text: "Check an uploaded dataset for gaps, noise and imbalance.",
        prompt: "Analyze the attached dataset for missing values, label noise and class imbalance, and recommend fixes."
    },
    {
        title: "Generate hypotheses from a research gap",
        text: "Turn an open problem into testable hypotheses.",
        prompt: "Given the research gap in [area], generate three testable hypotheses and an experiment plan for each."
    }
];


/* ---------------- dialog ---------------- */

function openDialog(title, html) {

    const dialog = document.getElementById("appDialog");

    if (!dialog) {

        return;

    }

    document.getElementById("appDialogTitle").textContent = title;

    document.getElementById("appDialogBody").innerHTML = html;

    dialog.hidden = false;

}

function closeDialog() {

    const dialog = document.getElementById("appDialog");

    if (dialog) {

        dialog.hidden = true;

    }

}

function openHelp() {

    openDialog("Help", `
        <h3 class="dialog-heading">Getting started</h3>
        <ol class="dialog-list">
            <li>Type a research question on the start screen and press Enter.</li>
            <li>Watch ARDA work through the 8 steps. The results panel opens when it finishes.</li>
            <li>Open the Report tab to download the report as Markdown or save it as a PDF.</li>
        </ol>

        <h3 class="dialog-heading">Files</h3>
        <ul class="dialog-list">
            <li>Use <strong>+</strong>, Attach PDF or Upload Dataset in the chat box, or drop files onto it.</li>
            <li>Files are saved in this browser. Find them under Library (PDFs) and Datasets.</li>
            <li>Each file can be up to 25 MB.</li>
        </ul>

        <h3 class="dialog-heading">Keyboard shortcuts</h3>
        <ul class="dialog-list">
            <li><strong>Enter</strong> sends. <strong>Shift + Enter</strong> adds a new line (changeable in Settings).</li>
            <li><strong>Esc</strong> closes menus and pop-ups.</li>
        </ul>

        <h3 class="dialog-heading">Questions</h3>
        <p><strong>Where is my data stored?</strong> Only in this browser. Settings → Data controls lets you export or delete it.</p>
        <p><strong>Are the results real?</strong> Not yet. This version shows simulated results until the ARDA backend is connected.</p>
    `);

}


/* ---------------- page builders ---------------- */

function projectsDone() {

    return ARDA_PROJECTS.filter(function (p) { return p.status === "done"; });

}

function filesOf(kind) {

    return ARDA_FILES.filter(function (f) { return f.kind === kind; });

}

function bestOf(p) {

    return p.result.experiments.reduce(function (a, b) {

        return parseFloat(b.recall10) > parseFloat(a.recall10) ? b : a;

    });

}

function projectRow(p) {

    return `<div class="list-row clickable" data-action="open-project" data-id="${attrText(p.id)}">
                <div class="file-icon">${p.status === "running" ? "…" : "◯"}</div>
                <div class="list-main">
                    <strong>${escapeHTML(p.title)}</strong>
                    <small>${escapeHTML(formatDate(p.createdAt))} · ${p.status === "done" ? "Completed" : "Running"}</small>
                </div>
            </div>`;

}

function pageHead(title, sub, buttonHTML) {

    return `<div class="page-head">
                <div><h2 class="page-title">${escapeHTML(title)}</h2><p class="page-sub">${escapeHTML(sub)}</p></div>
                ${buttonHTML || ""}
            </div>`;

}

function buildHome() {

    const name = (ARDA_SETTINGS.name || "").trim() || "Research User";

    const stats = [
        [ARDA_PROJECTS.length, "Research"],
        [projectsDone().length, "Completed"],
        [filesOf("pdf").length, "PDFs"],
        [filesOf("dataset").length, "Datasets"]
    ];

    return `
        ${pageHead(ardaT("home.welcome", { name: name }), ardaT("home.sub"),
            '<button type="button" class="settings-btn" data-action="new-research">＋ ' + escapeHTML(ardaT("btn.newResearch")) + "</button>")}

        <div class="stat-grid">
            ${stats.map(function (s) {
                return `<div class="stat-card"><strong>${s[0]}</strong><span>${s[1]}</span></div>`;
            }).join("")}
        </div>

        <h3 class="section-title">Quick start</h3>
        <div class="template-grid">
            ${TEMPLATES.slice(0, 3).map(function (t, i) {
                return `<button type="button" class="template-card" data-action="use-template" data-index="${i}">
                            <strong>${escapeHTML(t.title)}</strong><span>${escapeHTML(t.text)}</span></button>`;
            }).join("")}
        </div>

        <h3 class="section-title">${escapeHTML(ardaT("recent.title"))}</h3>
        <div class="list-card">
            ${ARDA_PROJECTS.length
                ? ARDA_PROJECTS.slice(0, 5).map(projectRow).join("")
                : '<p class="empty-state">No research yet. Start one with New Research.</p>'}
        </div>`;

}

function buildFilesPage(kind) {

    const isPdf = kind === "pdf";

    const files = filesOf(kind);

    const title = isPdf ? ardaT("nav.library") : ardaT("nav.datasets");

    const sub = isPdf
        ? "Papers you upload are saved in this browser and can be attached to any research."
        : "Datasets you upload are saved in this browser and can be attached to any research.";

    const button = '<button type="button" class="settings-btn" data-action="upload" data-kind="' + kind + '">' +
        (isPdf ? "＋ Upload PDF" : "＋ Upload dataset") + "</button>";

    const rows = files.map(function (f) {

        const used = ARDA_PROJECTS.filter(function (p) {

            return (p.files || []).some(function (x) { return x.id === f.id; });

        }).length;

        return `<div class="list-row file-row" data-name="${attrText(f.name.toLowerCase())}">
                    <div class="file-icon">${isPdf ? "PDF" : "DATA"}</div>
                    <div class="list-main">
                        <strong>${escapeHTML(f.name)}</strong>
                        <small>${formatSize(f.size)} · Added ${escapeHTML(formatDate(f.addedAt))}${used ? " · Used in " + used + " research" : ""}</small>
                    </div>
                    <div class="row-actions">
                        <button type="button" class="mini-btn" data-action="${isPdf ? "file-open" : "file-preview"}" data-id="${attrText(f.id)}">${isPdf ? "Open" : "Preview"}</button>
                        <button type="button" class="mini-btn" data-action="file-download" data-id="${attrText(f.id)}">Download</button>
                        <button type="button" class="mini-btn" data-action="file-use" data-id="${attrText(f.id)}">Use</button>
                        <button type="button" class="mini-btn danger" data-action="file-delete" data-id="${attrText(f.id)}">Delete</button>
                    </div>
                </div>`;

    }).join("");

    return `
        ${pageHead(title, sub, button)}
        ${files.length ? '<input type="search" class="settings-input page-search" data-filter placeholder="Search files">' : ""}
        <div class="list-card" id="fileList">
            ${rows || `<div class="empty-state">
                <p>No ${isPdf ? "PDFs" : "datasets"} yet.</p>
                <button type="button" class="settings-btn" data-action="upload" data-kind="${kind}">${isPdf ? "Upload a PDF" : "Upload a dataset"}</button>
            </div>`}
        </div>`;

}

function buildExperiments() {

    const done = projectsDone();

    const rows = done.map(function (p) {

        const best = bestOf(p);

        return `<tr data-action="open-tab" data-tab="experiments" data-id="${attrText(p.id)}">
                    <td>${escapeHTML(p.title)}</td>
                    <td>${escapeHTML(best.model)}</td>
                    <td>${best.recall10}</td>
                    <td>${best.mrr}</td>
                    <td>${escapeHTML(formatDate(p.createdAt))}</td>
                </tr>`;

    }).join("");

    return `
        ${pageHead(ardaT("nav.experiments"), "The best result from every finished research. Click a row to see the full table.")}
        <div class="list-card">
            ${done.length ? `<div class="experiment-table-wrapper"><table class="experiment-table clickable-rows">
                <thead><tr><th>Research</th><th>Best model</th><th>Recall@10</th><th>MRR</th><th>Date</th></tr></thead>
                <tbody>${rows}</tbody></table></div>`
                : '<p class="empty-state">No finished research yet. Experiment results appear here when a research completes.</p>'}
        </div>`;

}

function buildReports() {

    const done = projectsDone();

    return `
        ${pageHead(ardaT("nav.reports"), "Reports from every finished research. Download them or save as PDF.")}
        <div class="list-card">
            ${done.length ? done.map(function (p) {
                return `<div class="list-row">
                    <div class="file-icon">DOC</div>
                    <div class="list-main">
                        <strong>${escapeHTML(p.title)}</strong>
                        <small>${escapeHTML(p.result.report.summary)}</small>
                    </div>
                    <div class="row-actions">
                        <button type="button" class="mini-btn" data-action="open-tab" data-tab="report" data-id="${attrText(p.id)}">Open</button>
                        <button type="button" class="mini-btn" data-action="report-md" data-id="${attrText(p.id)}">Download .md</button>
                        <button type="button" class="mini-btn" data-action="report-pdf" data-id="${attrText(p.id)}">Save as PDF</button>
                    </div>
                </div>`;
            }).join("") : '<p class="empty-state">No reports yet. A report is created when a research completes.</p>'}
        </div>`;

}

function buildTemplates() {

    return `
        ${pageHead(ardaT("nav.templates"), "Start from a ready-made research question. Replace the [brackets] with your own details.")}
        <div class="template-grid">
            ${TEMPLATES.map(function (t, i) {
                return `<button type="button" class="template-card" data-action="use-template" data-index="${i}">
                            <strong>${escapeHTML(t.title)}</strong><span>${escapeHTML(t.text)}</span></button>`;
            }).join("")}
        </div>`;

}

function buildPage(view) {

    if (view === "home") { return buildHome(); }

    if (view === "library") { return buildFilesPage("pdf"); }

    if (view === "datasets") { return buildFilesPage("dataset"); }

    if (view === "experiments") { return buildExperiments(); }

    if (view === "reports") { return buildReports(); }

    if (view === "templates") { return buildTemplates(); }

    return "";

}


/* ---------------- showing a page ---------------- */

function renderView(force) {

    const root = document.getElementById("researchArea");

    const page = document.getElementById("pageView");

    if (!root || !page) {

        return;

    }

    const isPage = currentView !== "chat";

    root.classList.toggle("view-page", isPage);

    document.querySelectorAll(".main-nav .nav-item").forEach(function (item) {

        item.classList.toggle("active", item.dataset.view === currentView);

    });

    if (!isPage) {

        page.innerHTML = "";

        page.dataset.view = "";

        return;

    }

    if (force || page.dataset.view !== currentView) {

        page.innerHTML = buildPage(currentView);

        page.dataset.view = currentView;

        page.scrollTop = 0;

    }

}

function setView(name) {

    currentView = name;

    panelOpen = false;

    renderAll();

    renderView(true);

}

function openProjectTab(id, tab) {

    openProject(id);

    currentTab = tab;

    panelOpen = true;

    renderAll();

}

function projectById(id) {

    return ARDA_PROJECTS.find(function (p) { return p.id === id; }) || null;

}


/* ---------------- start-up ---------------- */

function initializePages() {

    document.querySelectorAll(".main-nav .nav-item").forEach(function (item) {

        item.addEventListener("click", function (event) {

            event.preventDefault();

            setView(item.dataset.view);

        });

    });

    document.querySelectorAll("[data-open-help]").forEach(function (item) {

        item.addEventListener("click", function (event) {

            event.preventDefault();

            openHelp();

        });

    });


    // dialog
    document.querySelectorAll("[data-close-dialog]").forEach(function (item) {

        item.addEventListener("click", closeDialog);

    });

    document.addEventListener("keydown", function (event) {

        if (event.key === "Escape") {

            closeDialog();

        }

    });

    const dialogBody = document.getElementById("appDialogBody");

    if (dialogBody) {

        dialogBody.addEventListener("click", function (event) {

            const pick = event.target.closest("[data-pick]");

            if (pick) {

                const meta = findFile(pick.dataset.pick);

                if (meta) { addPending(meta); }

                closeDialog();

            }

        });

    }


    // page actions
    const page = document.getElementById("pageView");

    if (!page) {

        return;

    }

    page.addEventListener("input", function (event) {

        if (event.target.matches("[data-filter]")) {

            const text = event.target.value.trim().toLowerCase();

            page.querySelectorAll("#fileList .file-row").forEach(function (row) {

                row.hidden = text && row.dataset.name.indexOf(text) === -1;

            });

        }

    });

    page.addEventListener("click", function (event) {

        const el = event.target.closest("[data-action]");

        if (!el) {

            return;

        }

        const action = el.dataset.action;

        const id = el.dataset.id;

        if (action === "open-project") { openProject(id); }

        else if (action === "open-tab") { openProjectTab(id, el.dataset.tab); }

        else if (action === "new-research") { newResearch(); }

        else if (action === "use-template") {

            newResearch();

            const input = document.querySelector(".chat-input");

            if (input) {

                input.value = TEMPLATES[Number(el.dataset.index)].prompt;

                input.focus();

            }

        }

        else if (action === "upload") { triggerUpload(el.dataset.kind, "library"); }

        else if (action === "file-open") { openFile(id); }

        else if (action === "file-preview") { previewDataset(id); }

        else if (action === "file-download") { downloadFile(id); }

        else if (action === "file-use") { useFileInNewResearch(id); }

        else if (action === "file-delete") {

            const meta = findFile(id);

            if (meta && confirm("Delete “" + meta.name + "” from this browser?")) {

                deleteFile(id).then(function () { showToast("File deleted"); });

            }

        }

        else if (action === "report-md") { if (projectById(id)) { downloadReport(projectById(id)); } }

        else if (action === "report-pdf") { if (projectById(id)) { printReport(projectById(id)); } }

    });

}

function openLibraryPicker() {

    if (!ARDA_FILES.length) {

        openDialog("Add from Library", "<p>Your library is empty. Use Attach PDF or Upload Dataset first.</p>");

        return;

    }

    openDialog("Add from Library", ARDA_FILES.map(function (f) {

        return `<button type="button" class="picker-row" data-pick="${attrText(f.id)}">
                    <span class="file-icon">${f.kind === "pdf" ? "PDF" : "DATA"}</span>
                    <span class="list-main"><strong>${escapeHTML(f.name)}</strong><small>${formatSize(f.size)}</small></span>
                </button>`;

    }).join(""));

}
