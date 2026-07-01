const uploadForm = document.getElementById('upload-form');
const queryForm = document.getElementById('query-form');
const uploadStatus = document.getElementById('upload-status');
const answerBox = document.getElementById('answer-box');
const sourcesList = document.getElementById('sources-list');

uploadForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const fileInput = document.getElementById('pdf-file');
  const file = fileInput.files[0];

  if (!file) {
    uploadStatus.textContent = 'Choose a PDF file first.';
    return;
  }

  const formData = new FormData();
  formData.append('file', file);

  uploadStatus.textContent = 'Building the index...';
  try {
    const response = await fetch('/api/upload', {
      method: 'POST',
      body: formData,
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || 'Upload failed.');
    }

    uploadStatus.textContent = `Indexed ${data.filename}.`;
    answerBox.textContent = 'Upload complete. You can now ask questions about the PDF.';
  } catch (error) {
    uploadStatus.textContent = error.message;
  }
});

queryForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const question = document.getElementById('question').value.trim();
  if (!question) {
    answerBox.textContent = 'Please enter a question.';
    return;
  }

  answerBox.textContent = 'Thinking...';
  sourcesList.innerHTML = '';

  try {
    const response = await fetch('/api/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || 'Query failed.');
    }

    const plainAnswer = data.answer.replace(/\*\*/g, '').replace(/\*/g, '');
    answerBox.textContent = plainAnswer;
    sourcesList.innerHTML = data.sources.map((source) => `<li>${source.filename} · page ${source.page}</li>`).join('');
  } catch (error) {
    answerBox.textContent = error.message;
  }
});
