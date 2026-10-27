/* ============================================================
   ARDA
   Autonomous Research & Development Agent
   FRONTEND JAVASCRIPT
   ============================================================ */


/* ============================================================
   GLOBAL ARDA DATA
   ============================================================ */

const ARDA_DATA = {

    research: {
        topic: "Effect of embedding models on RAG retrieval performance",
        domain: "Natural Language Processing",
        objective: "Compare at least 3 embedding models and provide experimental results.",
        constraints: "Python, open-source datasets",
        status: "Running"
    },

    papers: [
        {
            title: "A Survey on Retrieval Augmented Generation",
            description: "Research Paper · RAG · Embeddings",
            type: "RAG"
        },
        {
            title: "BGE: Large-scale Embedding Model",
            description: "Embeddings · Retrieval",
            type: "Embedding"
        },
        {
            title: "E5: Text Embeddings from LLMs",
            description: "Embeddings · NLP",
            type: "NLP"
        }
    ],

    evidence: [
        {
            title: "Evidence 01",
            text: "Embedding model choice can influence semantic retrieval quality in RAG systems."
        },
        {
            title: "Evidence 02",
            text: "Different embedding models may produce different rankings for the same query-document collection."
        },
        {
            title: "Evidence 03",
            text: "Retrieval performance can be evaluated using metrics such as Recall@K and MRR."
        },
        {
            title: "Evidence 04",
            text: "Domain-specific embedding models may behave differently from general-purpose models."
        }
    ],

    experiments: [
        { model: "OpenAI Embedding", recall5: "0.72", recall10: "0.81", mrr: "0.66", precision5: "0.68" },
        { model: "Sentence-BERT",    recall5: "0.69", recall10: "0.78", mrr: "0.63", precision5: "0.64" },
        { model: "BGE",              recall5: "0.82", recall10: "0.89", mrr: "0.76", precision5: "0.78" },
        { model: "E5",               recall5: "0.80", recall10: "0.87", mrr: "0.73", precision5: "0.76" }
    ],

    hypothesis:
        "Different embedding models will produce measurable differences in RAG retrieval performance when evaluated under the same dataset and retrieval conditions.",

    report: {
        title: "Final Research Report",
        summary: "This report presents a structured investigation of embedding models and their effect on RAG retrieval performance.",
        problem: "Determine whether different embedding models produce measurable differences in retrieval performance.",
        literature: "Relevant literature on Retrieval Augmented Generation, semantic retrieval, and embedding models was reviewed.",
        gap: "A controlled comparison of multiple embedding models under consistent retrieval conditions can provide useful experimental evidence.",
        experiment: "Multiple embedding models are evaluated using the same dataset, queries, retrieval configuration, and evaluation metrics.",
        conclusion: "The frontend currently displays simulated experimental results. Real results will be supplied by the ARDA backend."
    }

};


/* ============================================================
   SAFETY NET
   If js/i18n.js is missing, the app still works in English.
   If one feature fails, the others keep running.
   ============================================================ */

if (typeof window.ardaT !== "function") {

    window.ardaT = function (key) {

        const word = String(key).split(".").pop();

        return word.charAt(0).toUpperCase() + word.slice(1);

    };

    console.warn("ARDA: js/i18n.js was not loaded. Language switching is off.");

}

if (typeof window.applyLanguage !== "function") {

    window.applyLanguage = function () {};

}


function safely(name, task) {

    try {

        task();

    }
    catch (error) {

        console.error("ARDA: " + name + " failed:", error);

    }

}


/* ============================================================
   SAVED SETTINGS
   Everything the Settings popup changes is stored in the browser
   under one key, so it is still there after a refresh.
   ============================================================ */

const SETTINGS_KEY = "arda-settings";

const DEFAULT_SETTINGS = {
    theme: "system",            // light | dark | system
    language: "en",
    enterToSend: true,
    deepResearch: true,
    webSearch: false,
    citation: "APA",
    notify: false,
    name: "Research User",
    username: "research.user",
    role: "Researcher",
    email: "researcher@arda.app",
    twoFactor: false,
    memberSince: ""
};

let ARDA_SETTINGS = loadSettings();


function loadSettings() {

    let saved = {};

    try {

        saved = JSON.parse(localStorage.getItem(SETTINGS_KEY)) || {};

        // older versions saved only the theme
        const legacyTheme = localStorage.getItem("arda-theme");

        if (legacyTheme && !saved.theme) {

            saved.theme = legacyTheme;

        }

    }
    catch (error) {

        saved = {};

    }

    return Object.assign({}, DEFAULT_SETTINGS, saved);

}


function saveSettings() {

    try {

        localStorage.setItem(SETTINGS_KEY, JSON.stringify(ARDA_SETTINGS));

    }
    catch (error) {

        console.log("Could not save settings.");

    }

}


/* Small message at the bottom of the screen */

let toastTimer = null;

function showToast(message) {

    const toast = document.getElementById("toast");

    if (!toast) {

        return;

    }

    toast.textContent = message;

    toast.classList.add("show");

    clearTimeout(toastTimer);

    toastTimer = setTimeout(function () {

        toast.classList.remove("show");

    }, 2200);

}


/* ============================================================
   INITIALIZATION
   ============================================================ */

document.addEventListener("DOMContentLoaded", function () {

    console.log("ARDA frontend initialized.");

    initializeARDA();

});


/* ============================================================
   MAIN INITIALIZER
   ============================================================ */

function initializeARDA() {

    safely("settings", initializeSettings);

    safely("research", initializeResearch);

    safely("files", initializeFiles);

    safely("pages", initializePages);

    safely("deep research", initializeDeepResearch);

    safely("general buttons", initializeGeneralButtons);

}


/* ============================================================
   SETTINGS POPUP
   Sections: General, Profile, Research, Data controls, Account
   Opens from the sidebar "Settings" link or the header avatar.
   ============================================================ */

let refreshThemeUI = function () {};


function initializeSettings() {

    const modal = document.getElementById("settingsModal");

    if (!modal) {

        console.error("ARDA: Settings popup (#settingsModal) not found in index.html.");

        return;

    }


    /* ---------- open / close (set up first so it always works) ---------- */

    const openers = document.querySelectorAll("[data-open-settings]");

    const closers = modal.querySelectorAll("[data-close-settings]");

    const navItems = modal.querySelectorAll(".settings-nav-item");

    const panels = modal.querySelectorAll(".settings-panel");

    const closeButton = modal.querySelector(".settings-close");

    let lastFocused = null;


    function openSettings() {

        lastFocused = document.activeElement;

        modal.hidden = false;

        document.body.classList.add("modal-open");

        if (closeButton) {

            closeButton.focus();

        }

    }


    function closeSettings() {

        modal.hidden = true;

        document.body.classList.remove("modal-open");

        if (lastFocused && lastFocused.focus) {

            lastFocused.focus();

        }

    }


    openers.forEach(function (opener) {

        opener.addEventListener("click", function (event) {

            event.preventDefault();

            openSettings();

        });

    });


    closers.forEach(function (closer) {

        closer.addEventListener("click", closeSettings);

    });


    document.addEventListener("keydown", function (event) {

        if (event.key === "Escape" && !modal.hidden) {

            closeSettings();

        }

    });


    navItems.forEach(function (item) {

        item.addEventListener("click", function () {

            const name = item.dataset.settingsTab;

            navItems.forEach(function (other) {

                other.classList.toggle("active", other === item);

            });

            panels.forEach(function (panel) {

                panel.classList.toggle(
                    "active",
                    panel.id === "settings-" + name
                );

            });

        });

    });


    /* ---------- the settings themselves ---------- */

    safely("language (initial)", function () {

        applyLanguage(ARDA_SETTINGS.language);

    });

    safely("profile", applyProfile);

    safely("account info", applyAccountInfo);

    safely("theme", initializeTheme);

    safely("language", initializeLanguage);

    safely("general settings", initializeGeneralSettings);

    safely("profile settings", initializeProfileSettings);

    safely("research settings", initializeResearchSettings);

    safely("data controls", initializeDataControls);

    safely("account settings", initializeAccountSettings);

}


/* ============================================================
   PROFILE TEXT EVERYWHERE (name, initial, role, email)
   ============================================================ */

function applyProfile() {

    const name = (ARDA_SETTINGS.name || "").trim() || "Research User";

    const initial = name.charAt(0).toUpperCase();


    document.querySelectorAll("[data-profile-name]").forEach(function (element) {

        element.textContent = name;

    });

    document.querySelectorAll("[data-profile-initial]").forEach(function (element) {

        element.textContent = initial;

    });

    document.querySelectorAll("[data-profile-role]").forEach(function (element) {

        element.textContent = ARDA_SETTINGS.role;

    });

    document.querySelectorAll("[data-profile-email]").forEach(function (element) {

        element.textContent = ARDA_SETTINGS.email;

    });

}


/* ============================================================
   THEME (Light / Dark / Auto)
   ============================================================ */

function initializeTheme() {

    const options = document.querySelectorAll(".theme-option");

    const hint = document.getElementById("themeHint");

    const media = window.matchMedia("(prefers-color-scheme: light)");


    function systemMode() {

        return media.matches ? "light" : "dark";

    }


    refreshThemeUI = function () {

        const choice = ARDA_SETTINGS.theme;

        const mode = choice === "system" ? systemMode() : choice;

        document.body.classList.toggle("light-mode", mode === "light");


        options.forEach(function (button) {

            const active = button.dataset.themeValue === choice;

            button.classList.toggle("active", active);

            button.setAttribute("aria-pressed", String(active));

        });


        if (hint) {

            hint.textContent =
                choice === "system"
                    ? ardaT("set.hintSystem", {
                        mode: ardaT("theme." + systemMode()).toLowerCase()
                    })
                    : ardaT("set.themeHint");

        }

    };


    refreshThemeUI();


    options.forEach(function (button) {

        button.addEventListener("click", function () {

            ARDA_SETTINGS.theme = button.dataset.themeValue;

            saveSettings();

            refreshThemeUI();

        });

    });


    // When Auto is selected, follow the device live
    function onSystemChange() {

        if (ARDA_SETTINGS.theme === "system") {

            refreshThemeUI();

        }

    }

    if (media.addEventListener) {

        media.addEventListener("change", onSystemChange);

    }
    else if (media.addListener) {

        media.addListener(onSystemChange);

    }

}


/* ============================================================
   LANGUAGE
   ============================================================ */

function initializeLanguage() {

    const select = document.getElementById("languageSelect");

    if (!select) {

        return;

    }


    const languages =
        typeof ARDA_LANGUAGES !== "undefined" ? ARDA_LANGUAGES : [["en", "English"]];

    languages.forEach(function (language) {

        const option = document.createElement("option");

        option.value = language[0];

        option.textContent = language[1];

        select.appendChild(option);

    });


    select.value = ARDA_SETTINGS.language;


    select.addEventListener("change", function () {

        ARDA_SETTINGS.language = select.value;

        saveSettings();

        applyLanguage(select.value);

        refreshThemeUI();

        applyAccountInfo();

        showToast(ardaT("toast.saved"));

    });

}


/* ============================================================
   GENERAL: Enter to send
   ============================================================ */

function initializeGeneralSettings() {

    const enterToggle = document.getElementById("prefEnterToSend");

    if (!enterToggle) {

        return;

    }

    enterToggle.checked = ARDA_SETTINGS.enterToSend;

    enterToggle.addEventListener("change", function () {

        ARDA_SETTINGS.enterToSend = enterToggle.checked;

        saveSettings();

        showToast(ardaT("toast.saved"));

    });

}


/* ============================================================
   PROFILE
   ============================================================ */

function initializeProfileSettings() {

    const nameInput = document.getElementById("profileName");

    const usernameInput = document.getElementById("profileUsername");

    const roleSelect = document.getElementById("profileRole");

    const saveButton = document.getElementById("profileSave");

    if (!nameInput || !usernameInput || !roleSelect || !saveButton) {

        return;

    }


    nameInput.value = ARDA_SETTINGS.name;

    usernameInput.value = ARDA_SETTINGS.username;

    roleSelect.value = ARDA_SETTINGS.role;


    saveButton.addEventListener("click", function () {

        const name = nameInput.value.trim();

        if (!name) {

            showToast(ardaT("toast.needName"));

            nameInput.focus();

            return;

        }

        ARDA_SETTINGS.name = name;

        ARDA_SETTINGS.username =
            usernameInput.value.trim().replace(/\s+/g, ".").toLowerCase() ||
            DEFAULT_SETTINGS.username;

        ARDA_SETTINGS.role = roleSelect.value;

        usernameInput.value = ARDA_SETTINGS.username;

        saveSettings();

        applyProfile();

        showToast(ardaT("toast.saved"));

    });

}


/* ============================================================
   RESEARCH DEFAULTS
   ============================================================ */

function initializeResearchSettings() {

    const deep = document.getElementById("prefDeepResearch");

    const web = document.getElementById("prefWebSearch");

    const citation = document.getElementById("prefCitation");

    const notify = document.getElementById("prefNotify");


    if (deep) {

        deep.checked = ARDA_SETTINGS.deepResearch;

        deep.addEventListener("change", function () {

            ARDA_SETTINGS.deepResearch = deep.checked;

            saveSettings();

            applyResearchDefaults();

            showToast(ardaT("toast.saved"));

        });

    }


    if (web) {

        web.checked = ARDA_SETTINGS.webSearch;

        web.addEventListener("change", function () {

            ARDA_SETTINGS.webSearch = web.checked;

            saveSettings();

            applyResearchDefaults();

            showToast(ardaT("toast.saved"));

        });

    }


    if (citation) {

        citation.value = ARDA_SETTINGS.citation;

        citation.addEventListener("change", function () {

            ARDA_SETTINGS.citation = citation.value;

            saveSettings();

            showToast(ardaT("toast.saved"));

        });

    }


    if (notify) {

        notify.checked = ARDA_SETTINGS.notify;

        notify.addEventListener("change", function () {

            if (!notify.checked) {

                ARDA_SETTINGS.notify = false;

                saveSettings();

                showToast(ardaT("toast.saved"));

                return;

            }

            // Turning on: ask the browser for permission
            if (!("Notification" in window)) {

                notify.checked = false;

                return;

            }

            Notification.requestPermission().then(function (permission) {

                const allowed = permission === "granted";

                notify.checked = allowed;

                ARDA_SETTINGS.notify = allowed;

                saveSettings();

                if (allowed) {

                    showToast(ardaT("toast.saved"));

                }

            });

        });

    }

}


/* Apply the saved defaults to the chat box */

function applyResearchDefaults() {

    const toggle = document.getElementById("deepResearchToggle");

    const webButton = document.getElementById("webSearchBtn");

    if (toggle) {

        toggle.checked = ARDA_SETTINGS.deepResearch;

    }

    if (webButton) {

        webButton.classList.toggle("active", ARDA_SETTINGS.webSearch);

    }

}


function notifyResearchDone() {

    if (!ARDA_SETTINGS.notify) {

        return;

    }

    if ("Notification" in window && Notification.permission === "granted") {

        new Notification("ARDA", { body: ardaT("notif.body") });

    }

}


/* ============================================================
   DATA CONTROLS: export, clear chat, reset
   ============================================================ */

function initializeDataControls() {

    const exportButton = document.getElementById("exportData");

    const clearButton = document.getElementById("clearChat");

    const resetButton = document.getElementById("resetSettings");


    if (exportButton) {

        exportButton.addEventListener("click", function () {

            const chat = [];

            document.querySelectorAll(".message").forEach(function (message) {

                const text = message.querySelector("p");

                chat.push({
                    from: message.classList.contains("user-message") ? "user" : "arda",
                    text: text ? text.textContent.trim() : ""
                });

            });

            const data = {
                exportedAt: new Date().toISOString(),
                settings: ARDA_SETTINGS,
                research: ARDA_DATA.research,
                hypothesis: ARDA_DATA.hypothesis,
                papers: ARDA_DATA.papers,
                evidence: ARDA_DATA.evidence,
                experiments: ARDA_DATA.experiments,
                report: ARDA_DATA.report,
                chat: chat,
                projects: typeof ARDA_PROJECTS !== "undefined" ? ARDA_PROJECTS : [],
                files: typeof ARDA_FILES !== "undefined" ? ARDA_FILES : []
            };

            const blob = new Blob(
                [JSON.stringify(data, null, 2)],
                { type: "application/json" }
            );

            const url = URL.createObjectURL(blob);

            const link = document.createElement("a");

            link.href = url;

            link.download = "arda-data.json";

            document.body.appendChild(link);

            link.click();

            link.remove();

            URL.revokeObjectURL(url);

            showToast(ardaT("toast.exported"));

        });

    }


    if (clearButton) {

        clearButton.addEventListener("click", function () {

            if (typeof clearAllProjects === "function") {

                clearAllProjects();

            }

        });

    }


    if (resetButton) {

        resetButton.addEventListener("click", function () {

            if (!confirm("Reset all ARDA settings to their defaults?")) {

                return;

            }

            try {

                localStorage.removeItem(SETTINGS_KEY);

                localStorage.removeItem("arda-theme");

            }
            catch (error) {}

            location.reload();

        });

    }

}


/* ============================================================
   ACCOUNT: email, log out, delete
   ============================================================ */

/* "Member since" date and the current device line */

function describeDevice() {

    const ua = navigator.userAgent || "";

    let browser = "Browser";

    if (/Edg\//.test(ua)) { browser = "Edge"; }
    else if (/OPR\//.test(ua)) { browser = "Opera"; }
    else if (/Firefox\//.test(ua)) { browser = "Firefox"; }
    else if (/Chrome\//.test(ua)) { browser = "Chrome"; }
    else if (/Safari\//.test(ua)) { browser = "Safari"; }

    let system = "";

    if (/Windows/.test(ua)) { system = "Windows"; }
    else if (/Android/.test(ua)) { system = "Android"; }
    else if (/iPhone|iPad/.test(ua)) { system = "iOS"; }
    else if (/Mac OS X/.test(ua)) { system = "macOS"; }
    else if (/Linux/.test(ua)) { system = "Linux"; }

    return system ? browser + " · " + system : browser;

}


function applyAccountInfo() {

    if (!ARDA_SETTINGS.memberSince) {

        ARDA_SETTINGS.memberSince = new Date().toISOString();

        saveSettings();

    }


    const dateElement = document.getElementById("accMemberDate");

    if (dateElement) {

        try {

            dateElement.textContent =
                new Date(ARDA_SETTINGS.memberSince).toLocaleDateString(
                    document.documentElement.lang || "en",
                    { month: "long", year: "numeric" }
                );

        }
        catch (error) {

            dateElement.textContent = ARDA_SETTINGS.memberSince.slice(0, 7);

        }

    }


    const deviceElement = document.getElementById("accDeviceInfo");

    if (deviceElement) {

        deviceElement.textContent =
            describeDevice() + " · " + ardaT("acc.deviceNow");

    }

}


function initializeAccountSettings() {

    /* ---------- email ---------- */

    const emailEdit = document.getElementById("emailEditBtn");

    const emailEditor = document.getElementById("emailEditor");

    const emailInput = document.getElementById("emailInput");

    const emailSave = document.getElementById("emailSave");

    const emailCancel = document.getElementById("emailCancel");


    function closeEmailEditor() {

        if (emailEditor) {

            emailEditor.hidden = true;

        }

    }


    if (emailEdit && emailEditor && emailInput) {

        emailEdit.addEventListener("click", function () {

            emailInput.value = ARDA_SETTINGS.email;

            emailEditor.hidden = false;

            emailInput.focus();

        });

    }

    if (emailCancel) {

        emailCancel.addEventListener("click", closeEmailEditor);

    }

    if (emailSave && emailInput) {

        emailSave.addEventListener("click", function () {

            const email = emailInput.value.trim();

            if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {

                showToast(ardaT("toast.invalidEmail"));

                emailInput.focus();

                return;

            }

            ARDA_SETTINGS.email = email;

            saveSettings();

            applyProfile();

            closeEmailEditor();

            showToast(ardaT("toast.saved"));

        });

    }


    /* ---------- password (checked here, never stored) ---------- */

    const pwEdit = document.getElementById("passwordEditBtn");

    const pwEditor = document.getElementById("passwordEditor");

    const pwCurrent = document.getElementById("pwCurrent");

    const pwNew = document.getElementById("pwNew");

    const pwConfirm = document.getElementById("pwConfirm");

    const pwSave = document.getElementById("pwSave");

    const pwCancel = document.getElementById("pwCancel");


    function closePasswordEditor() {

        if (pwEditor) {

            pwEditor.hidden = true;

        }

        [pwCurrent, pwNew, pwConfirm].forEach(function (field) {

            if (field) {

                field.value = "";

            }

        });

    }


    if (pwEdit && pwEditor) {

        pwEdit.addEventListener("click", function () {

            pwEditor.hidden = false;

            if (pwCurrent) {

                pwCurrent.focus();

            }

        });

    }

    if (pwCancel) {

        pwCancel.addEventListener("click", closePasswordEditor);

    }

    if (pwSave && pwCurrent && pwNew && pwConfirm) {

        pwSave.addEventListener("click", function () {

            if (!pwCurrent.value) {

                showToast(ardaT("toast.needCurrent"));

                pwCurrent.focus();

                return;

            }

            if (pwNew.value.length < 8) {

                showToast(ardaT("toast.passwordShort"));

                pwNew.focus();

                return;

            }

            if (pwNew.value !== pwConfirm.value) {

                showToast(ardaT("toast.passwordMismatch"));

                pwConfirm.focus();

                return;

            }

            // The real password change will be done by the backend later.
            closePasswordEditor();

            showToast(ardaT("toast.passwordUpdated"));

        });

    }


    /* ---------- two-factor switch ---------- */

    const twoFactor = document.getElementById("prefTwoFactor");

    if (twoFactor) {

        twoFactor.checked = ARDA_SETTINGS.twoFactor;

        twoFactor.addEventListener("change", function () {

            ARDA_SETTINGS.twoFactor = twoFactor.checked;

            saveSettings();

            showToast(ardaT("toast.saved"));

        });

    }


    /* ---------- log out / delete ---------- */

    const logoutButton = document.getElementById("logoutButton");

    const deleteButton = document.getElementById("deleteAccount");


    if (logoutButton) {

        logoutButton.addEventListener("click", function () {

            if (confirm("Log out of ARDA?")) {

                alert("Log out will be connected to the backend later.");

            }

        });

    }

    if (deleteButton) {

        deleteButton.addEventListener("click", function () {

            const answer = prompt(
                "This removes all ARDA data saved in this browser.\n\n" +
                "Type DELETE to confirm."
            );

            if (answer !== "DELETE") {

                return;

            }

            try {

                Object.keys(localStorage).forEach(function (key) {

                    if (key.indexOf("arda-") === 0) {

                        localStorage.removeItem(key);

                    }

                });

                indexedDB.deleteDatabase("arda-files");

            }
            catch (error) {}

            location.reload();

        });

    }

}


/* ============================================================
   DEEP RESEARCH + WEB SEARCH (chat box)
   ============================================================ */

function initializeDeepResearch() {

    const toggle = document.getElementById("deepResearchToggle");

    const webButton = document.getElementById("webSearchBtn");


    // Start from the defaults chosen in Settings
    applyResearchDefaults();


    if (toggle) {

        toggle.addEventListener("change", function () {

            console.log("Deep Research:", toggle.checked);

        });

    }


    if (webButton) {

        webButton.addEventListener("click", function () {

            webButton.classList.toggle("active");

            console.log(
                "Web Search:",
                webButton.classList.contains("active")
            );

        });

    }

}


/* ============================================================
   GENERAL BUTTONS
   ============================================================ */

function initializeGeneralButtons() {

    const buttons = document.querySelectorAll("button");


    buttons.forEach(function (button) {

        button.addEventListener("click", function () {

            console.log("Button:", button.textContent.trim());

        });

    });

}


/* ============================================================
   ESCAPE HTML
   ============================================================ */

function escapeHTML(text) {

    const div = document.createElement("div");

    div.textContent = text;

    return div.innerHTML;

}


/* ============================================================
   ESCAPE HTML ATTRIBUTES
   ============================================================ */

function escapeAttribute(text) {

    return String(text)
        .replace(/'/g, "\\'")
        .replace(/"/g, "&quot;");

}
