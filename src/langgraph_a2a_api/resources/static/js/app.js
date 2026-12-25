(function() {
  'use strict';

  const state = {
    contexts: {},
    currentContextId: null,
    currentTaskId: null,
    isSending: false,
    hitlState: null,
    hitlDecisions: {},
    abortController: null,
  };

  const elements = {};

  function init() {
    cacheElements();
    bindEvents();
    setApiBaseUrl();
    createNewContext();
    loadState();
  }

  function cacheElements() {
    elements.contextSelect = document.getElementById('contextSelect');
    elements.newContextBtn = document.getElementById('newContextBtn');
    elements.contextIdInput = document.getElementById('contextIdInput');
    elements.taskIdInput = document.getElementById('taskIdInput');
    elements.messageMetaInput = document.getElementById('messageMetaInput');
    elements.taskMetaInput = document.getElementById('taskMetaInput');
    elements.configInput = document.getElementById('configInput');
    elements.validateMetaBtn = document.getElementById('validateMetaBtn');
    elements.validateTaskMetaBtn = document.getElementById('validateTaskMetaBtn');
    elements.validateConfigBtn = document.getElementById('validateConfigBtn');
    elements.metaStatus = document.getElementById('metaStatus');
    elements.taskMetaStatus = document.getElementById('taskMetaStatus');
    elements.configStatus = document.getElementById('configStatus');
    elements.apiBaseUrl = document.getElementById('apiBaseUrl');
    elements.chatMessages = document.getElementById('chatMessages');
    elements.messageInput = document.getElementById('messageInput');
    elements.sendBtn = document.getElementById('sendBtn');
    elements.clearChatBtn = document.getElementById('clearChatBtn');
    elements.exportChatBtn = document.getElementById('exportChatBtn');
    elements.hitlPanel = document.getElementById('hitlPanel');
    elements.hitlCardsContainer = document.getElementById('hitlCardsContainer');
    elements.submitAllHitlBtn = document.getElementById('submitAllHitlBtn');
    elements.hitlProgressLabel = document.getElementById('hitlProgressLabel');
    elements.closeHitlBtn = document.getElementById('closeHitlBtn');
  }

  function bindEvents() {
    elements.newContextBtn.addEventListener('click', createNewContext);
    elements.contextSelect.addEventListener('change', switchContext);
    elements.validateMetaBtn.addEventListener('click', () => validateJson('messageMeta'));
    elements.validateTaskMetaBtn.addEventListener('click', () => validateJson('taskMeta'));
    elements.validateConfigBtn.addEventListener('click', () => validateJson('config'));
    elements.sendBtn.addEventListener('click', handleSendBtnClick);
    elements.messageInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSendBtnClick();
      }
    });
    elements.clearChatBtn.addEventListener('click', clearChat);
    elements.exportChatBtn.addEventListener('click', exportChat);
    elements.closeHitlBtn.addEventListener('click', () => elements.hitlPanel.classList.add('hidden'));
    elements.submitAllHitlBtn.addEventListener('click', submitAllHitlResponses);
  }

  function setApiBaseUrl() {
    const protocol = window.location.protocol;
    const host = window.location.host;
    const basePath = window.location.pathname.replace(/\/chat\/?$/, '');
    elements.apiBaseUrl.value = `${protocol}//${host}${basePath}`;
  }

  function getBaseUrl() {
    return elements.apiBaseUrl.value.replace(/\/$/, '');
  }

  function generateId() {
    return crypto.randomUUID ? crypto.randomUUID() : 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, c => {
      const r = Math.random() * 16 | 0;
      return (c === 'x' ? r : (r & 0x3 | 0x8)).toString(16);
    });
  }

  function createNewContext() {
    const contextId = generateId();
    state.contexts[contextId] = {
      id: contextId,
      taskId: null,
      messages: [],
      createdAt: new Date().toISOString(),
    };
    state.currentContextId = contextId;
    state.currentTaskId = null;
    updateContextSelector();
    updateContextDisplay();
    clearChat();
  }

  function switchContext() {
    const contextId = elements.contextSelect.value;
    if (contextId && state.contexts[contextId]) {
      state.currentContextId = contextId;
      state.currentTaskId = state.contexts[contextId].taskId;
      updateContextDisplay();
      renderChatHistory();
      elements.hitlPanel.classList.add('hidden');
      state.hitlState = null;
      state.hitlDecisions = {};
    }
  }

  function updateContextSelector() {
    elements.contextSelect.innerHTML = '';
    Object.keys(state.contexts).sort((a, b) => {
      return new Date(state.contexts[b].createdAt) - new Date(state.contexts[a].createdAt);
    }).forEach(id => {
      const option = document.createElement('option');
      option.value = id;
      const ctx = state.contexts[id];
      const msgCount = ctx.messages.length;
      option.textContent = `${id.slice(0, 8)}... (${msgCount} msgs)`;
      if (id === state.currentContextId) {
        option.selected = true;
      }
      elements.contextSelect.appendChild(option);
    });
  }

  function updateContextDisplay() {
    elements.contextIdInput.value = state.currentContextId || '';
    elements.taskIdInput.value = state.currentTaskId || '';
  }

  function getCurrentContext() {
    return state.contexts[state.currentContextId];
  }

  function validateJson(type) {
    let input, statusEl;
    if (type === 'messageMeta') {
      input = elements.messageMetaInput.value.trim();
      statusEl = elements.metaStatus;
    } else if (type === 'taskMeta') {
      input = elements.taskMetaInput.value.trim();
      statusEl = elements.taskMetaStatus;
    } else {
      input = elements.configInput.value.trim();
      statusEl = elements.configStatus;
    }

    if (!input) {
      statusEl.textContent = 'empty';
      statusEl.className = 'status-indicator valid';
      return true;
    }

    try {
      JSON.parse(input);
      statusEl.textContent = 'valid';
      statusEl.className = 'status-indicator valid';
      return true;
    } catch (e) {
      statusEl.textContent = 'invalid';
      statusEl.className = 'status-indicator invalid';
      return false;
    }
  }

  function getJsonInput(type) {
    let input;
    if (type === 'messageMeta') {
      input = elements.messageMetaInput.value.trim();
    } else if (type === 'taskMeta') {
      input = elements.taskMetaInput.value.trim();
    } else {
      input = elements.configInput.value.trim();
    }
    if (!input) return {};
    try {
      return JSON.parse(input);
    } catch {
      return null;
    }
  }

  function handleSendBtnClick() {
    if (state.isSending || state.hitlState) {
      cancelTask();
    } else {
      sendMessage();
    }
  }

  function setBtnCancel(active) {
    if (active) {
      elements.sendBtn.textContent = 'Cancel';
      elements.sendBtn.classList.add('btn-cancel');
      elements.sendBtn.disabled = false;
    } else {
      elements.sendBtn.textContent = 'Send';
      elements.sendBtn.classList.remove('btn-cancel');
      elements.sendBtn.disabled = false;
    }
  }

  async function cancelTask() {
    const taskId = state.currentTaskId || state.hitlState?.id;
    if (state.abortController) {
      state.abortController.abort();
      state.abortController = null;
    }

    if (taskId) {
      try {
        await fetch(`${getBaseUrl()}/tasks/${taskId}:cancel`, {
          method: 'POST',
          headers: { 'X-A2A-Protocol-Version': '1.0' },
        });
      } catch (e) { /* ignore */ }
    }

    removeLoadingMessage();
    elements.hitlPanel.classList.add('hidden');
    state.hitlState = null;
    state.hitlDecisions = {};
    state.isSending = false;
    state.currentTaskId = null;
    const context = getCurrentContext();
    if (context) context.taskId = null;
    updateContextDisplay();
    setBtnCancel(false);
    addSystemMessage('Task canceled');
  }

  async function consumeSSE(response) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let lastEvent = null;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop();

      for (const part of parts) {
        lastEvent = parseSSEPart(part, lastEvent);
      }
    }
    // Process any remaining buffer
    if (buffer.trim()) {
      lastEvent = parseSSEPart(buffer, lastEvent);
    }
    return lastEvent;
  }

  function parseSSEPart(part, lastEvent) {
    const lines = part.split(/\r?\n/);
    let eventType = 'message';
    let data = '';
    for (const line of lines) {
      if (line.startsWith('event:')) eventType = line.slice(6).trim();
      else if (line.startsWith('data:')) data += (data ? '\n' : '') + line.slice(5).trim();
    }
    if (!data) return lastEvent;
    try {
      const event = JSON.parse(data);
      if (eventType === 'error') {
        addErrorMessage(`Stream error: ${JSON.stringify(event)}`);
        return lastEvent;
      }
      // Extract taskId as early as possible for cancel support
      const taskId = event.statusUpdate?.taskId || event.task?.id;
      if (taskId && !state.currentTaskId) {
        state.currentTaskId = taskId;
        const context = getCurrentContext();
        if (context) context.taskId = taskId;
      }
      const status = event.statusUpdate?.status || event.task?.status;
      if (status?.message?.parts) {
        if (status.message.role === 'ROLE_USER') {
          return event;
        }
        const displayParts = status.message.parts.filter(p => !(p.data && p.data.type === 'tool_result') && !p.url && !p.raw);
        const text = displayParts.map(p => p.text || (p.data && JSON.stringify(p.data, null, 2)) || '').filter(Boolean).join('\n');
        if (text) updateLoadingMessage(text);
      }
      return event;
    } catch (e) { return lastEvent; }
  }

  async function sendMessage() {
    if (state.isSending) return;

    const text = elements.messageInput.value.trim();
    if (!text) return;

    const messageMeta = getJsonInput('messageMeta');
    if (messageMeta === null) {
      addSystemMessage('Invalid message metadata JSON');
      return;
    }

    const config = getJsonInput('config');
    if (config === null) {
      addSystemMessage('Invalid configuration JSON');
      return;
    }

    state.isSending = true;
    state.abortController = new AbortController();
    setBtnCancel(true);
    elements.messageInput.value = '';

    addUserMessage(text);

    const context = getCurrentContext();
    const messageId = generateId();

    const messagePayload = {
      messageId: messageId,
      contextId: state.currentContextId,
      role: 'ROLE_USER',
      parts: [{ text: text }],
      metadata: messageMeta,
    };

    if (state.currentTaskId) {
      messagePayload.taskId = state.currentTaskId;
    }

    const requestBody = {
      message: messagePayload,
      configuration: config,
      metadata: getJsonInput('taskMeta') || {},
    };

    addLoadingMessage();

    try {
      const response = await fetch(`${getBaseUrl()}/message:stream`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-A2A-Protocol-Version': '1.0',
        },
        body: JSON.stringify(requestBody),
        signal: state.abortController.signal,
      });

      if (!response.ok) {
        const errText = await response.text();
        removeLoadingMessage();
        throw new Error(`HTTP ${response.status}: ${errText}`);
      }

      const lastEvent = await consumeSSE(response);

      removeLoadingMessage();

      if (!lastEvent) {
        throw new Error('No events received from stream');
      }

      handleResponse(lastEvent, text);
    } catch (error) {
      removeLoadingMessage();
      if (error.name === 'AbortError') return;
      addErrorMessage(`Request failed: ${error.message}`);
      state.isSending = false;
      setBtnCancel(false);
    }
  }

  function handleResponse(data, userText) {
    const context = getCurrentContext();

    let task = data.task;
    let message = data.message;

    // Handle streaming statusUpdate format
    if (!task && !message && data.statusUpdate) {
      task = { id: data.statusUpdate.taskId, status: data.statusUpdate.status };
    }

    if (!message && task?.status?.message) {
      message = task.status.message;
    }

    if (!task && message) {
      task = {
        id: message.taskId || generateId(),
        contextId: message.contextId || state.currentContextId,
        status: { state: 'TASK_STATE_COMPLETED', message: message },
        artifacts: [],
      };
    }

    if (!task) {
      addSystemMessage('No task or message in response');
      state.isSending = false;
      setBtnCancel(false);
      return;
    }

    const taskState = task.status?.state || 'TASK_STATE_UNKNOWN';
    const statusMessage = task.status?.message;

    if (statusMessage && statusMessage.role === 'ROLE_AGENT' && statusMessage.parts) {
      addAgentMessageFromParts(statusMessage.parts);
    }

    addDebugPayload(task.id);

    if (taskState === 'TASK_STATE_INPUT_REQUIRED') {
      state.currentTaskId = task.id;
      context.taskId = task.id;
      showHitlPanel(task);
    } else {
      state.currentTaskId = null;
      context.taskId = null;
      elements.hitlPanel.classList.add('hidden');
      state.hitlState = null;
      state.hitlDecisions = {};
    }

    updateContextDisplay();

    if (taskState === 'TASK_STATE_COMPLETED') {
      addSystemMessage(`Task completed: ${task.id.slice(0, 8)}`);
    } else if (taskState === 'TASK_STATE_FAILED') {
      addSystemMessage(`Task failed: ${task.id.slice(0, 8)}`);
    }

    state.isSending = false;
    setBtnCancel(!!state.hitlState);
  }

  function showHitlPanel(task) {
    state.hitlState = task;
    state.hitlDecisions = {};  // Map: hitl_id -> decision object

    const parts = task.status?.message?.parts || task.artifacts?.flatMap(a => a.parts) || [];
    const interruptParts = parts.filter(p => p.data && p.data.hitl_id);

    state.hitlState.interruptParts = interruptParts;

    elements.hitlCardsContainer.innerHTML = '';

    if (interruptParts.length === 0) {
      // Fallback: show raw parts JSON
      const fallbackCard = document.createElement('div');
      fallbackCard.className = 'hitl-card';
      fallbackCard.innerHTML = `
        <div class="hitl-card-header"><span class="hitl-card-title">Raw Parts</span></div>
        <pre class="json-display">${JSON.stringify(parts, null, 2)}</pre>
      `;
      elements.hitlCardsContainer.appendChild(fallbackCard);
    } else {
      interruptParts.forEach((part, index) => {
        const card = createHitlCard(part, index);
        elements.hitlCardsContainer.appendChild(card);
      });
    }

    updateHitlProgress();
    elements.hitlPanel.classList.remove('hidden');
  }

  function createHitlCard(part, index) {
    const hitlId = part.data.hitl_id;
    const content = part.data.content || {};
    const actionRequests = content.action_requests || [];
    const reviewConfigs = content.review_configs || [];

    const card = document.createElement('div');
    card.className = 'hitl-card';
    card.dataset.hitlId = hitlId;
    card.dataset.index = index;

    const header = document.createElement('div');
    header.className = 'hitl-card-header';
    header.innerHTML = `
      <span class="hitl-card-title">HITL #${index + 1}</span>
      <span class="hitl-card-id">${hitlId}</span>
      <span class="hitl-card-status" id="cardStatus_${index}">⏳ 0/${actionRequests.length || 1}</span>
    `;
    card.appendChild(header);

    if (actionRequests.length === 0) {
      const allowedDecisions = ['approve', 'reject', 'respond'];
      const actionBlock = createActionBlock(hitlId, index, 0, null, allowedDecisions);
      card.appendChild(actionBlock);
    } else {
      actionRequests.forEach((action, actionIdx) => {
        const config = reviewConfigs[actionIdx] || reviewConfigs[0] || {};
        const allowedDecisions = config.allowed_decisions || ['approve', 'reject', 'respond'];
        const actionBlock = createActionBlock(hitlId, index, actionIdx, action, allowedDecisions);
        card.appendChild(actionBlock);
      });
    }

    return card;
  }

  function createActionBlock(hitlId, cardIndex, actionIdx, action, allowedDecisions) {
    const blockId = `${cardIndex}_${actionIdx}`;
    const block = document.createElement('div');
    block.className = 'hitl-action-block';

    if (action) {
      block.innerHTML += `
        <div class="hitl-action-item">
          <span class="hitl-action-name">${action.name}</span>
          <pre class="hitl-action-args">${JSON.stringify(action.args, null, 2)}</pre>
        </div>
      `;
    }

    const decisionsDiv = document.createElement('div');
    decisionsDiv.className = 'hitl-card-decisions';
    allowedDecisions.forEach(type => {
      const btn = document.createElement('button');
      btn.className = `hitl-btn ${type}-btn`;
      btn.dataset.type = type;
      btn.dataset.blockId = blockId;
      btn.textContent = type.charAt(0).toUpperCase() + type.slice(1);
      btn.addEventListener('click', () => selectActionDecision(hitlId, cardIndex, actionIdx, type, block));
      decisionsDiv.appendChild(btn);
    });
    block.appendChild(decisionsDiv);

    const formDiv = document.createElement('div');
    formDiv.className = 'hitl-card-form hidden';
    formDiv.id = `actionForm_${blockId}`;
    formDiv.innerHTML = `
      <textarea class="hitl-card-input" id="actionInput_${blockId}" rows="2" placeholder="Enter message..."></textarea>
      <div class="hitl-card-edit hidden" id="actionEdit_${blockId}">
        <h6>Edited Action (JSON):</h6>
        <textarea class="hitl-card-edit-input" id="actionEditInput_${blockId}" rows="3" placeholder='{"name": "tool_name", "args": {}}'></textarea>
      </div>
    `;
    block.appendChild(formDiv);

    return block;
  }

  function selectActionDecision(hitlId, cardIndex, actionIdx, type, block) {
    block.querySelectorAll('.hitl-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.type === type);
    });

    const blockId = `${cardIndex}_${actionIdx}`;
    const form = document.getElementById(`actionForm_${blockId}`);
    const input = document.getElementById(`actionInput_${blockId}`);
    const editSection = document.getElementById(`actionEdit_${blockId}`);

    if (type === 'approve') {
      form.classList.add('hidden');
      editSection.classList.add('hidden');
    } else if (type === 'reject') {
      form.classList.remove('hidden');
      input.placeholder = 'Rejection reason (optional)...';
      editSection.classList.add('hidden');
    } else if (type === 'respond') {
      form.classList.remove('hidden');
      input.placeholder = 'Response message...';
      editSection.classList.add('hidden');
    } else if (type === 'edit') {
      form.classList.remove('hidden');
      input.placeholder = 'Edit message (optional)...';
      editSection.classList.remove('hidden');
    }

    if (!state.hitlDecisions[hitlId]) {
      state.hitlDecisions[hitlId] = {};
    }
    state.hitlDecisions[hitlId][actionIdx] = { type, blockId };

    const interruptPart = state.hitlState.interruptParts.find(p => p.data.hitl_id === hitlId);
    const totalActions = (interruptPart.data.content?.action_requests || []).length || 1;
    const decidedCount = Object.keys(state.hitlDecisions[hitlId]).length;
    const statusEl = document.getElementById(`cardStatus_${cardIndex}`);
    if (statusEl) {
      if (decidedCount >= totalActions) {
        statusEl.textContent = `✓ ${decidedCount}/${totalActions}`;
        statusEl.className = 'hitl-card-status decided';
      } else {
        statusEl.textContent = `⏳ ${decidedCount}/${totalActions}`;
        statusEl.className = 'hitl-card-status';
      }
    }

    updateHitlProgress();
  }

  function updateHitlProgress() {
    const interruptParts = state.hitlState?.interruptParts || [];
    let totalActions = 0;
    let decidedActions = 0;
    interruptParts.forEach(p => {
      const actions = (p.data.content?.action_requests || []).length || 1;
      totalActions += actions;
      const cardDecisions = state.hitlDecisions[p.data.hitl_id];
      if (cardDecisions) {
        decidedActions += Object.keys(cardDecisions).length;
      }
    });

    elements.hitlProgressLabel.textContent = `${decidedActions}/${totalActions} decided`;
    elements.submitAllHitlBtn.disabled = decidedActions < totalActions;
  }

  function submitAllHitlResponses() {
    if (!state.hitlState) return;

    const interruptParts = state.hitlState.interruptParts || [];

    const responseParts = interruptParts.map((part, idx) => {
      const hitlId = part.data.hitl_id;
      const cardDecisions = state.hitlDecisions[hitlId] || {};
      const actionRequests = part.data.content?.action_requests || [];
      const totalActions = actionRequests.length || 1;

      const decisions = [];
      for (let actionIdx = 0; actionIdx < totalActions; actionIdx++) {
        const decisionInfo = cardDecisions[actionIdx];
        if (!decisionInfo) {
          addSystemMessage(`Decision missing for HITL #${idx + 1}, action #${actionIdx + 1}`);
          return null;
        }

        let decision = { type: decisionInfo.type };
        const blockId = decisionInfo.blockId;
        const inputEl = document.getElementById(`actionInput_${blockId}`);
        const editInputEl = document.getElementById(`actionEditInput_${blockId}`);
        const message = inputEl ? inputEl.value.trim() : '';
        const editJson = editInputEl ? editInputEl.value.trim() : '';

        if (decisionInfo.type === 'reject' && message) {
          decision.message = message;
        } else if (decisionInfo.type === 'respond') {
          if (!message) {
            addSystemMessage(`Response message is required for HITL #${idx + 1}, action #${actionIdx + 1}`);
            return null;
          }
          decision.message = message;
        } else if (decisionInfo.type === 'edit') {
          if (editJson) {
            try {
              decision.edited_action = JSON.parse(editJson);
            } catch (e) {
              addSystemMessage(`Invalid JSON in edited action for HITL #${idx + 1}, action #${actionIdx + 1}`);
              return null;
            }
          } else {
            addSystemMessage(`Edited action JSON is required for HITL #${idx + 1}, action #${actionIdx + 1}`);
            return null;
          }
        }

        decisions.push(decision);
      }

      return {
        data: {
          hitl_id: hitlId,
          decisions: decisions,
        }
      };
    });

    // Check if any part failed validation
    if (responseParts.some(p => p === null)) return;

    const messageMeta = getJsonInput('messageMeta') || {};
    const config = getJsonInput('config') || {};
    const taskId = state.hitlState.id;
    const messageId = generateId();

    const requestBody = {
      message: {
        messageId: messageId,
        contextId: state.currentContextId,
        taskId: taskId,
        role: 'ROLE_USER',
        parts: responseParts,
        metadata: messageMeta,
      },
      configuration: config,
      metadata: getJsonInput('taskMeta') || {},
    };

    // Clean up HITL panel
    elements.hitlPanel.classList.add('hidden');
    const decisionSummary = interruptParts.map(p => {
      const d = state.hitlDecisions[p.data.hitl_id];
      return `${p.data.hitl_id}: ${d.type}`;
    }).join(', ');
    state.hitlState = null;
    state.hitlDecisions = {};

    addUserMessage(`[HITL Response] ${decisionSummary}`);
    addLoadingMessage();

    state.isSending = true;
    state.abortController = new AbortController();
    setBtnCancel(true);

    (async () => {
      try {
        const response = await fetch(`${getBaseUrl()}/message:stream`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-A2A-Protocol-Version': '1.0',
          },
          body: JSON.stringify(requestBody),
          signal: state.abortController.signal,
        });

        if (!response.ok) {
          const errText = await response.text();
          removeLoadingMessage();
          throw new Error(`HTTP ${response.status}: ${errText}`);
        }

        const lastEvent = await consumeSSE(response);
        removeLoadingMessage();

        if (!lastEvent) {
          throw new Error('No events received from stream');
        }

        handleResponse(lastEvent, '[HITL Response]');
      } catch (error) {
        removeLoadingMessage();
        if (error.name === 'AbortError') return;
        addErrorMessage(`HITL request failed: ${error.message}`);
        state.isSending = false;
        setBtnCancel(false);
      }
    })();
  }

  function addUserMessage(text) {
    const context = getCurrentContext();
    context.messages.push({ role: 'user', content: text, timestamp: new Date().toISOString() });
    appendMessageToChat('user', text);
    updateContextSelector();
  }

  function addAgentMessageFromParts(parts) {
    const context = getCurrentContext();
    let displayText = '';
    let hasNonText = false;

    parts.forEach(part => {
      if (part.text) {
        displayText += part.text;
      } else if (part.data) {
        hasNonText = true;
        displayText += '\n[Data]: ' + JSON.stringify(part.data, null, 2);
      } else if (part.raw) {
        hasNonText = true;
        displayText += '\n[Raw data]';
      } else if (part.url) {
        hasNonText = true;
        displayText += '\n[URL]: ' + part.url;
      }
    });

    if (!displayText) {
      displayText = JSON.stringify(parts, null, 2);
      hasNonText = true;
    }

    context.messages.push({ role: 'agent', content: displayText, parts: parts, timestamp: new Date().toISOString() });
    appendMessageToChat('agent', displayText, hasNonText, parts);
    updateContextSelector();
  }

  function addSystemMessage(text) {
    const context = getCurrentContext();
    context.messages.push({ role: 'system', content: text, timestamp: new Date().toISOString() });
    appendMessageToChat('system', text);
  }

  function addErrorMessage(text) {
    appendMessageToChat('error', text);
  }

  function addLoadingMessage() {
    const div = document.createElement('div');
    div.className = 'message agent loading';
    div.id = 'loadingMsg';
    div.innerHTML = '<div class="message-content typing-indicator">Thinking</div>';
    elements.chatMessages.appendChild(div);
    scrollToBottom();
  }

  function updateLoadingMessage(text) {
    const loading = document.getElementById('loadingMsg');
    if (!loading) return;
    const content = loading.querySelector('.message-content');
    if (content) {
      content.classList.remove('typing-indicator');
      content.textContent += (content.textContent ? '\n' : '') + text;
      scrollToBottom();
    }
  }

  function removeLoadingMessage() {
    const loading = document.getElementById('loadingMsg');
    if (!loading) return;
    const content = loading.querySelector('.message-content');
    if (content && content.textContent && !content.classList.contains('typing-indicator')) {
      // Keep as persistent thinking message
      loading.removeAttribute('id');
      loading.classList.remove('loading');
      loading.classList.add('thinking');
      const header = document.createElement('div');
      header.className = 'message-header';
      header.textContent = `THINKING - ${new Date().toLocaleTimeString()}`;
      loading.insertBefore(header, content);
    } else {
      loading.remove();
    }
  }

  function appendMessageToChat(role, content, isJson = false, parts = null) {
    const div = document.createElement('div');
    div.className = `message ${role}`;

    const header = document.createElement('div');
    header.className = 'message-header';
    header.textContent = `${role.toUpperCase()} - ${new Date().toLocaleTimeString()}`;
    div.appendChild(header);

    const contentDiv = document.createElement('div');
    contentDiv.className = `message-content ${isJson ? 'json-content' : ''}`;
    contentDiv.textContent = content;
    div.appendChild(contentDiv);

    if (parts && parts.length > 0) {
      const toggleBtn = document.createElement('button');
      toggleBtn.className = 'btn-small';
      toggleBtn.textContent = 'Show Parts JSON';
      toggleBtn.style.marginTop = '8px';
      toggleBtn.addEventListener('click', () => {
        if (toggleBtn.textContent === 'Show Parts JSON') {
          const jsonPre = document.createElement('pre');
          jsonPre.className = 'json-display';
          jsonPre.style.marginTop = '8px';
          jsonPre.textContent = JSON.stringify(parts, null, 2);
          div.appendChild(jsonPre);
          toggleBtn.textContent = 'Hide Parts JSON';
        } else {
          const jsonPre = div.querySelector('.json-display');
          if (jsonPre) jsonPre.remove();
          toggleBtn.textContent = 'Show Parts JSON';
        }
      });
      div.appendChild(toggleBtn);
    }

    elements.chatMessages.appendChild(div);
    scrollToBottom();
  }

  function renderChatHistory() {
    elements.chatMessages.innerHTML = '';
    const context = getCurrentContext();
    if (!context) return;

    context.messages.forEach(msg => {
      if (msg.role === 'agent' && msg.parts) {
        appendMessageToChat('agent', msg.content, true, msg.parts);
      } else {
        appendMessageToChat(msg.role, msg.content);
      }
    });
  }

  function clearChat() {
    const context = getCurrentContext();
    if (context) {
      context.messages = [];
      updateContextSelector();
    }
    elements.chatMessages.innerHTML = '';
  }

  function exportChat() {
    const context = getCurrentContext();
    if (!context) return;

    const exportData = {
      contextId: state.currentContextId,
      taskId: state.currentTaskId,
      messages: context.messages,
      exportedAt: new Date().toISOString(),
    };

    const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `chat-${state.currentContextId.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function addDebugPayload(taskId) {
    if (!taskId) return;
    const div = document.createElement('div');
    div.className = 'message system';

    const toggleBtn = document.createElement('button');
    toggleBtn.className = 'btn-small';
    toggleBtn.textContent = '🔍 Show Task Detail';
    toggleBtn.style.opacity = '0.5';
    toggleBtn.style.fontSize = '11px';

    toggleBtn.addEventListener('click', async () => {
      if (toggleBtn.textContent === '🔍 Show Task Detail') {
        try {
          const resp = await fetch(`${getBaseUrl()}/tasks/${taskId}`, {
            headers: { 'X-A2A-Protocol-Version': '1.0' },
          });
          const data = await resp.json();
          const pre = document.createElement('pre');
          pre.className = 'json-display';
          pre.style.marginTop = '8px';
          pre.style.maxHeight = '400px';
          pre.style.overflow = 'auto';
          pre.textContent = JSON.stringify(data, null, 2);
          div.appendChild(pre);
          toggleBtn.textContent = '🔍 Hide Task Detail';
        } catch (e) {
          addErrorMessage(`Failed to fetch task: ${e.message}`);
        }
      } else {
        const pre = div.querySelector('.json-display');
        if (pre) pre.remove();
        toggleBtn.textContent = '🔍 Show Task Detail';
      }
      scrollToBottom();
    });

    div.appendChild(toggleBtn);
    elements.chatMessages.appendChild(div);
    scrollToBottom();
  }

  function scrollToBottom() {
    elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
  }

  function loadState() {
    try {
      const saved = localStorage.getItem('a2a-chat-state');
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed.contexts && Object.keys(parsed.contexts).length > 0) {
          state.contexts = parsed.contexts;
          state.currentContextId = parsed.currentContextId || Object.keys(state.contexts)[0];
          state.currentTaskId = state.contexts[state.currentContextId]?.taskId || null;
          updateContextSelector();
          updateContextDisplay();
          renderChatHistory();
        }
      }
    } catch (e) {
      console.warn('Failed to load saved state:', e);
    }
  }

  function saveState() {
    try {
      localStorage.setItem('a2a-chat-state', JSON.stringify({
        contexts: state.contexts,
        currentContextId: state.currentContextId,
      }));
    } catch (e) {
      console.warn('Failed to save state:', e);
    }
  }

  setInterval(saveState, 5000);

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
