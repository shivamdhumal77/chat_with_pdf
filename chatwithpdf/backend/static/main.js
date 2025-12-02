document.addEventListener("DOMContentLoaded", () => {
  const fileInput = document.getElementById("file-input");
  const uploadBtn = document.getElementById("upload-btn");
  const uploadStatus = document.getElementById("upload-status");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const chatMessages = document.getElementById("chat-messages");

  // Upload and process PDFs
  uploadBtn.addEventListener("click", async () => {
    const files = fileInput.files;
    if (!files || files.length === 0) {
      uploadStatus.textContent = "Please select at least one PDF file.";
      uploadStatus.style.color = "red";
      return;
    }

    const formData = new FormData();
    for (const file of files) {
      if (file.type !== "application/pdf") {
        uploadStatus.textContent = "Only PDF files are allowed.";
        uploadStatus.style.color = "red";
        return;
      }
      formData.append("files", file);
    }

    uploadStatus.textContent = "Uploading and processing...";
    uploadStatus.style.color = "black";

    try {
      const response = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });

      const result = await response.json();
      if (result.success) {
        uploadStatus.textContent = `Processed ${result.processed_files.length} file(s).`;
        uploadStatus.style.color = "green";
      } else {
        uploadStatus.textContent = `Error: ${result.message}`;
        uploadStatus.style.color = "red";
      }
    } catch (error) {
      uploadStatus.textContent = `Upload failed: ${error.message}`;
      uploadStatus.style.color = "red";
    }
  });

  // Handle chat messages
  chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const question = chatInput.value.trim();
    if (!question) return;

    // Display user message
    const userMessage = document.createElement("div");
    userMessage.className = "msg-row user";
    userMessage.innerHTML = `<div class="bubble user">${question}</div>`;
    chatMessages.appendChild(userMessage);
    chatMessages.scrollTop = chatMessages.scrollHeight; // Auto-scroll to the latest message
    chatInput.value = "";

    // Send question to backend
    try {
      const response = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });

      const result = await response.json();
      const botMessage = document.createElement("div");
      botMessage.className = "msg-row bot";
      botMessage.innerHTML = `<div class="bubble bot">${result.answer}</div>`;
      chatMessages.appendChild(botMessage);
      chatMessages.scrollTop = chatMessages.scrollHeight; // Auto-scroll to the latest message
    } catch (error) {
      const errorMessage = document.createElement("div");
      errorMessage.className = "msg-row bot";
      errorMessage.innerHTML = `<div class="bubble bot">Error: ${error.message}</div>`;
      chatMessages.appendChild(errorMessage);
      chatMessages.scrollTop = chatMessages.scrollHeight; // Auto-scroll to the latest message
    }
  });
});
