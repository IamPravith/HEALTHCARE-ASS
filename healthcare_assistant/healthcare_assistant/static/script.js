const chatWindow = document.getElementById('chat-window');
const chatForm = document.getElementById('chat-form');
const chatInput = document.getElementById('chat-input');
const moodChip = document.getElementById('mood-chip');
const moodLabel = document.getElementById('mood-label');
const appointmentList = document.getElementById('appointment-list');
const micButton = document.getElementById('mic-button');

function addBubble(text, sender, extraClass) {
  const bubble = document.createElement('div');
  bubble.className = `bubble ${sender}${extraClass ? ' ' + extraClass : ''}`;
  const p = document.createElement('p');
  p.textContent = text;
  bubble.appendChild(p);
  chatWindow.appendChild(bubble);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return bubble;
}

function addTypingIndicator() {
  const bubble = document.createElement('div');
  bubble.className = 'bubble bot typing';
  bubble.innerHTML = '<span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span>';
  chatWindow.appendChild(bubble);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return bubble;
}

function updateMoodChip(mood) {
  if (!mood) return;
  moodChip.dataset.mood = mood;
  const labels = {
    positive: 'Mood: positive',
    neutral: 'Mood: steady',
    low: 'Mood: a little low',
    distressed: 'Mood: distressed',
  };
  moodLabel.textContent = labels[mood] || 'Mood: —';
}

async function sendMessage(text) {
  addBubble(text, 'user');
  chatInput.value = '';
  const typingBubble = addTypingIndicator();

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text }),
    });
    const data = await res.json();
    typingBubble.remove();

    const isEmergency = data.intent === 'emergency_physical' || data.intent === 'crisis_self_harm';
    addBubble(data.response, 'bot', isEmergency ? 'emergency' : null);

    if (data.mood) updateMoodChip(data.mood);
    refreshAppointments();
  } catch (err) {
    typingBubble.remove();
    addBubble("Sorry, I couldn't reach the server. Please check your connection and try again.", 'bot');
  }
}

chatForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const text = chatInput.value.trim();
  if (text) sendMessage(text);
});

document.querySelectorAll('.quick-action').forEach((btn) => {
  btn.addEventListener('click', () => sendMessage(btn.dataset.prompt));
});

async function refreshAppointments() {
  try {
    const res = await fetch('/api/appointments');
    const data = await res.json();
    appointmentList.innerHTML = '';

    if (!data.appointments || data.appointments.length === 0) {
      appointmentList.innerHTML = '<li class="empty-state">No appointments yet.</li>';
      return;
    }

    data.appointments.forEach((appt) => {
      const li = document.createElement('li');
      li.innerHTML = `
        <span class="appt-dept">${appt.department}</span>
        <span class="appt-meta">${appt.appointment_date} · ${appt.appointment_time} · #${appt.id}</span>
        <button class="appt-cancel" data-id="${appt.id}">Cancel</button>
      `;
      appointmentList.appendChild(li);
    });

    appointmentList.querySelectorAll('.appt-cancel').forEach((btn) => {
      btn.addEventListener('click', async () => {
        await fetch(`/api/appointments/${btn.dataset.id}/cancel`, { method: 'POST' });
        refreshAppointments();
      });
    });
  } catch (err) {
    // Silently ignore - sidebar just won't update this cycle
  }
}

refreshAppointments();

// --- Voice input via the browser's native Web Speech API ---
// No network access needed for this; runs entirely client-side. Falls back
// gracefully (disabled button) on browsers without support, e.g. Firefox.
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognizer = null;
let listening = false;

if (SpeechRecognition) {
  recognizer = new SpeechRecognition();
  recognizer.continuous = false;
  recognizer.interimResults = false;
  recognizer.lang = 'en-US';

  recognizer.onresult = (event) => {
    const transcript = event.results[0][0].transcript;
    chatInput.value = transcript;
  };
  recognizer.onend = () => {
    listening = false;
    micButton.classList.remove('mic-active');
  };
  recognizer.onerror = () => {
    listening = false;
    micButton.classList.remove('mic-active');
  };

  micButton.addEventListener('click', () => {
    if (listening) {
      recognizer.stop();
    } else {
      listening = true;
      micButton.classList.add('mic-active');
      recognizer.start();
    }
  });
} else {
  micButton.disabled = true;
  micButton.title = 'Voice input is not supported in this browser';
  micButton.style.opacity = '0.4';
}
