"""Small in-app editor for the conversation provider and model."""
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                               QLabel, QLineEdit, QMessageBox, QVBoxLayout)


class SettingsDialog(QDialog):
    PROVIDERS = (("Google Gemini — Cloud", "gemini"), ("Ollama — Local", "ollama"),
                 ("PMM", "pmm"), ("OpenAI-compatible service", "openai_compat"))

    def __init__(self, config, apply, parent=None):
        super().__init__(parent)
        self.setWindowTitle("K.A.T.E. Settings")
        self.setMinimumWidth(410)
        self._apply = apply
        self._models = {key: config[key].get("model", "") for _, key in self.PROVIDERS}
        self._previous = None
        self.provider = QComboBox()
        self.provider.setObjectName("settings-provider")
        for label, key in self.PROVIDERS:
            self.provider.addItem(label, key)
        self.model = QLineEdit()
        self.model.setObjectName("settings-model")
        self.url = QLineEdit(config["openai_compat"].get("url", ""))
        self.url.setObjectName("settings-url")
        self.url.setPlaceholderText("https://example.com/v1")
        self.url_label = QLabel("Service URL")
        form = QFormLayout()
        form.addRow("AI provider", self.provider)
        form.addRow("Model", self.model)
        form.addRow(self.url_label, self.url)
        self.note = QLabel("Changes apply to the next conversation. API keys remain in .env.")
        self.note.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.note)
        layout.addWidget(buttons)
        self.provider.currentIndexChanged.connect(self._provider_changed)
        selected = self.provider.findData(config["conversation"]["backend"])
        self.provider.setCurrentIndex(max(selected, 0))
        self._provider_changed()

    def _provider_changed(self):
        if self._previous is not None:
            self._models[self._previous] = self.model.text()
        current = self.provider.currentData()
        self._previous = current
        self.model.setText(self._models[current])
        compatible = current == "openai_compat"
        self.url.setVisible(compatible)
        self.url_label.setVisible(compatible)

    def _save(self):
        try:
            self._apply(self.provider.currentData(), self.model.text(), self.url.text())
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "Could not save settings", str(error))
            return
        self.accept()
