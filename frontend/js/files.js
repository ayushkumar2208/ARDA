/* ============================================================
   ARDA - FILES (PDFs and datasets)
   - Upload from the chat box (+ menu, Attach PDF, Upload Dataset)
     or from the Library / Datasets pages
   - File details are kept in localStorage, the file itself in
     IndexedDB, so everything is still there after a refresh
   - Attached files show as chips above the input and are saved
     with the research they were sent with
   ============================================================ */

const FILES_META_KEY = "arda-files-meta";
const FILES_DB_NAME = "arda-files";
const MAX_FILE_BYTES = 25 * 1024 * 1024;
const PDF_EXTENSIONS = ["pdf"];
const DATASET_EXTENSIONS = ["csv", "tsv", "json", "xlsx", "xls", "txt"];

let ARDA_FILES = [];
let pendingAttachments = [];
let uploadContext = "chat";
let dbPromise = null;


/* ---------------- helpers ---------------- */

function kindOfName(name) {

    const extension = String(name).split(".").pop().toLowerCase();

    if (PDF_EXTENSIONS.indexOf(extension) !== -1) { return "pdf"; }

    if (DATASET_EXTENSIONS.indexOf(extension) !== -1) { return "dataset"; }

    return "";

}

function formatSize(bytes) {

    if (bytes < 1024) { return bytes + " B"; }

    if (bytes < 1024 * 1024) { return Math.round(bytes / 1024) + " KB"; }

    return (bytes / 1024 / 1024).toFixed(1) + " MB";

}

function findFile(id) {

    return ARDA_FILES.find(function (f) { return f.id === id; }) || null;

}

function loadFileMeta() {

    try {

        const saved = JSON.parse(localStorage.getItem(FILES_META_KEY));

        ARDA_FILES = Array.isArray(saved) ? saved : [];

    }
    catch (error) {

        ARDA_FILES = [];

    }

}

function saveFileMeta() {

    try {

        localStorage.setItem(FILES_META_KEY, JSON.stringify(ARDA_FILES));

    }
    catch (error) {

        console.log("Could not save file list.");

    }

}


/* ---------------- IndexedDB (the file contents) ---------------- */

function openDB() {

    if (!dbPromise) {

        dbPromise = new Promise(function (resolve, reject) {

            if (!window.indexedDB) {

                reject(new Error("IndexedDB is not available"));

                return;

            }

            const request = indexedDB.open(FILES_DB_NAME, 1);

            request.onupgradeneeded = function () {

                request.result.createObjectStore("files", { keyPath: "id" });

            };

            request.onsuccess = function () { resolve(request.result); };

            request.onerror = function () { reject(request.error); };

        });

    }

    return dbPromise;

}

function dbRun(mode, action) {

    return openDB().then(function (db) {

        return new Promise(function (resolve, reject) {

            const transaction = db.transaction("files", mode);

            const request = action(transaction.objectStore("files"));

            transaction.oncomplete = function () { resolve(request ? request.result : undefined); };

            transaction.onerror = function () { reject(transaction.error); };

            transaction.onabort = function () { reject(transaction.error); };

        });

    });

}

function readAsBuffer(file) {

    return new Promise(function (resolve, reject) {

        const reader = new FileReader();

        reader.onload = function () { resolve(reader.result); };

        reader.onerror = function () { reject(reader.error); };

        reader.readAsArrayBuffer(file);

    });

}

function getFileBlob(id) {

    const meta = findFile(id);

    return dbRun("readonly", function (store) { return store.get(id); }).then(function (record) {

        if (!record) {

            throw new Error("File data not found");

        }

        return new Blob([record.data], { type: (meta && meta.mime) || record.mime || "" });

    });

}


/* ---------------- add / open / download / delete ---------------- */

function addFiles(fileList, wantedKind, attachToChat) {

    const files = Array.from(fileList || []);

    const added = [];

    let chain = Promise.resolve();

    files.forEach(function (file) {

        chain = chain.then(function () {

            if (kindOfName(file.name) !== wantedKind) {

                showToast(wantedKind === "pdf"
                    ? "Please choose a PDF file"
                    : "Please choose a CSV, TSV, JSON, XLSX or TXT file");

                return null;

            }

            if (file.size > MAX_FILE_BYTES) {

                showToast(file.name + " is larger than 25 MB");

                return null;

            }

            return readAsBuffer(file).then(function (buffer) {

                const id = "f" + Date.now() + Math.floor(Math.random() * 1000);

                return dbRun("readwrite", function (store) {

                    return store.put({ id: id, data: buffer, mime: file.type || "" });

                }).then(function () {

                    const meta = {
                        id: id,
                        name: file.name,
                        kind: wantedKind,
                        size: file.size,
                        mime: file.type || "",
                        addedAt: new Date().toISOString()
                    };

                    ARDA_FILES.unshift(meta);

                    added.push(meta);

                });

            }).catch(function (error) {

                console.error("ARDA: could not save file", error);

                showToast("Could not save " + file.name);

            });

        });

    });

    return chain.then(function () {

        if (added.length) {

            saveFileMeta();

            if (attachToChat) {

                added.forEach(addPending);

            }

            showToast(added.length === 1 ? "File added" : added.length + " files added");

            refreshPage();

        }

        return added;

    });

}

function openFile(id) {

    getFileBlob(id).then(function (blob) {

        const url = URL.createObjectURL(blob);

        window.open(url, "_blank");

        setTimeout(function () { URL.revokeObjectURL(url); }, 60000);

    }).catch(function () {

        showToast("Could not open this file");

    });

}

function downloadFile(id) {

    const meta = findFile(id);

    getFileBlob(id).then(function (blob) {

        const url = URL.createObjectURL(blob);

        const link = document.createElement("a");

        link.href = url;

        link.download = meta ? meta.name : "file";

        document.body.appendChild(link);

        link.click();

        link.remove();

        URL.revokeObjectURL(url);

    }).catch(function () {

        showToast("Could not download this file");

    });

}

function deleteFile(id) {

    return dbRun("readwrite", function (store) { return store.delete(id); })
        .catch(function () {})
        .then(function () {

            ARDA_FILES = ARDA_FILES.filter(function (f) { return f.id !== id; });

            pendingAttachments = pendingAttachments.filter(function (f) { return f.id !== id; });

            saveFileMeta();

            renderChips();

            refreshPage();

        });

}

function wipeAllFiles() {

    ARDA_FILES = [];

    pendingAttachments = [];

    saveFileMeta();

    renderChips();

    try {

        indexedDB.deleteDatabase(FILES_DB_NAME);

    }
    catch (error) {}

    dbPromise = null;

}


/* ---------------- dataset preview ---------------- */

function parseDelimited(text, delimiter, maxRows) {

    const rows = [];

    let row = [];

    let field = "";

    let quoted = false;

    for (let i = 0; i < text.length && rows.length < maxRows; i++) {

        const ch = text[i];

        if (quoted) {

            if (ch === '"' && text[i + 1] === '"') { field += '"'; i++; }
            else if (ch === '"') { quoted = false; }
            else { field += ch; }

        }
        else if (ch === '"') { quoted = true; }
        else if (ch === delimiter) { row.push(field); field = ""; }
        else if (ch === "\n" || ch === "\r") {

            if (ch === "\r" && text[i + 1] === "\n") { i++; }

            row.push(field); field = "";

            rows.push(row); row = [];

        }
        else { field += ch; }

    }

    if ((field || row.length) && rows.length < maxRows) {

        row.push(field);

        rows.push(row);

    }

    return rows;

}

function previewDataset(id) {

    const meta = findFile(id);

    if (!meta) {

        return;

    }

    const extension = meta.name.split(".").pop().toLowerCase();

    if (extension === "xlsx" || extension === "xls") {

        openDialog(meta.name, "<p>Preview is not available for Excel files. Use Download to open it in Excel.</p>");

        return;

    }

    getFileBlob(id).then(function (blob) {

        return new Promise(function (resolve, reject) {

            const reader = new FileReader();

            reader.onload = function () { resolve(String(reader.result)); };

            reader.onerror = function () { reject(reader.error); };

            reader.readAsText(blob.slice(0, 200000));

        });

    }).then(function (text) {

        if (extension === "csv" || extension === "tsv") {

            const rows = parseDelimited(text, extension === "tsv" ? "\t" : ",", 16);

            const header = rows.shift() || [];

            openDialog(meta.name,
                '<p class="dialog-note">First ' + rows.length + " rows</p>" +
                '<div class="experiment-table-wrapper"><table class="experiment-table preview-table"><thead><tr>' +
                header.map(function (h) { return "<th>" + escapeHTML(h) + "</th>"; }).join("") +
                "</tr></thead><tbody>" +
                rows.map(function (r) {
                    return "<tr>" + r.map(function (c) { return "<td>" + escapeHTML(c) + "</td>"; }).join("") + "</tr>";
                }).join("") +
                "</tbody></table></div>");

            return;

        }

        let shown = text;

        if (extension === "json") {

            try { shown = JSON.stringify(JSON.parse(text), null, 2); } catch (error) {}

        }

        openDialog(meta.name, '<pre class="dialog-pre">' + escapeHTML(shown.slice(0, 4000)) +
            (shown.length > 4000 ? "\n…" : "") + "</pre>");

    }).catch(function () {

        showToast("Could not preview this file");

    });

}


/* ---------------- chat attachments (chips) ---------------- */

function addPending(meta) {

    if (pendingAttachments.some(function (f) { return f.id === meta.id; })) {

        return;

    }

    pendingAttachments.push({ id: meta.id, name: meta.name, kind: meta.kind, size: meta.size });

    renderChips();

}

function renderChips() {

    const box = document.getElementById("attachmentChips");

    if (!box) {

        return;

    }

    box.innerHTML = pendingAttachments.map(function (f) {

        return `<span class="attach-chip">
                    <span class="attach-kind">${f.kind === "pdf" ? "PDF" : "DATA"}</span>
                    <span class="attach-name">${escapeHTML(f.name)}</span>
                    <button type="button" data-remove="${attrText(f.id)}" aria-label="Remove">✕</button>
                </span>`;

    }).join("");

}

function takePendingAttachments() {

    const taken = pendingAttachments.map(function (f) {

        return { id: f.id, name: f.name, kind: f.kind };

    });

    pendingAttachments = [];

    renderChips();

    return taken;

}

function useFileInNewResearch(id) {

    const meta = findFile(id);

    if (!meta) {

        return;

    }

    newResearch();

    addPending(meta);

    showToast("File attached. Type your question.");

}

function triggerUpload(kind, context) {

    uploadContext = context;

    const input = document.getElementById(kind === "pdf" ? "pdfInput" : "datasetInput");

    if (input) {

        input.click();

    }

}


/* ---------------- start-up ---------------- */

function initializeFiles() {

    loadFileMeta();

    const pdfInput = document.getElementById("pdfInput");

    const datasetInput = document.getElementById("datasetInput");

    [[pdfInput, "pdf"], [datasetInput, "dataset"]].forEach(function (pair) {

        const input = pair[0];

        if (!input) {

            return;

        }

        input.addEventListener("change", function () {

            const chosen = Array.from(input.files || []);

            input.value = "";

            addFiles(chosen, pair[1], uploadContext === "chat");

        });

    });


    const attachPdf = document.getElementById("attachPdfBtn");

    const uploadDataset = document.getElementById("uploadDatasetBtn");

    if (attachPdf) { attachPdf.addEventListener("click", function () { triggerUpload("pdf", "chat"); }); }

    if (uploadDataset) { uploadDataset.addEventListener("click", function () { triggerUpload("dataset", "chat"); }); }


    // + menu
    const plus = document.getElementById("plusBtn");

    const menu = document.getElementById("plusMenu");

    if (plus && menu) {

        plus.addEventListener("click", function (event) {

            event.stopPropagation();

            menu.hidden = !menu.hidden;

        });

        menu.addEventListener("click", function (event) {

            const action = event.target.dataset.plus;

            menu.hidden = true;

            if (action === "pdf") { triggerUpload("pdf", "chat"); }

            if (action === "dataset") { triggerUpload("dataset", "chat"); }

            if (action === "library" && typeof openLibraryPicker === "function") { openLibraryPicker(); }

        });

        document.addEventListener("click", function (event) {

            if (!event.target.closest("#plusMenu") && event.target !== plus) {

                menu.hidden = true;

            }

        });

        document.addEventListener("keydown", function (event) {

            if (event.key === "Escape") { menu.hidden = true; }

        });

    }


    // remove a chip
    const chips = document.getElementById("attachmentChips");

    if (chips) {

        chips.addEventListener("click", function (event) {

            const button = event.target.closest("[data-remove]");

            if (button) {

                pendingAttachments = pendingAttachments.filter(function (f) {

                    return f.id !== button.dataset.remove;

                });

                renderChips();

            }

        });

    }


    // drag and drop onto the chat box
    const box = document.querySelector(".chat-container");

    if (box) {

        box.addEventListener("dragover", function (event) {

            event.preventDefault();

            box.classList.add("drag-over");

        });

        box.addEventListener("dragleave", function () {

            box.classList.remove("drag-over");

        });

        box.addEventListener("drop", function (event) {

            event.preventDefault();

            box.classList.remove("drag-over");

            const dropped = Array.from(event.dataTransfer ? event.dataTransfer.files : []);

            const pdfs = dropped.filter(function (f) { return kindOfName(f.name) === "pdf"; });

            const data = dropped.filter(function (f) { return kindOfName(f.name) === "dataset"; });

            if (pdfs.length) { addFiles(pdfs, "pdf", true); }

            if (data.length) { addFiles(data, "dataset", true); }

            if (!pdfs.length && !data.length && dropped.length) {

                showToast("Unsupported file type");

            }

        });

    }

    renderChips();

}
