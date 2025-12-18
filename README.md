# 📄 Rename Control Number Script

## 📋 System Requirements

| Component | Requirement | Details |
|-----------|-------------|---------|
| **Operating System** | Windows, macOS, or Linux | Tested on M1 Pro |
| **Python** | Version 3.8 or higher | Download from [python.org](https://python.org) |
| **Ollama** | Required for local AI analysis | Download from [ollama.ai](https://ollama.ai) |
| **Default Model** | llama2 | Automatically downloaded |

---

## 🚀 Instalación Rápida
Prerrequisitos
- Python 3.8 o superior
- Git (para clonar el repositorio)
- Ollama (para IA local)

### Paso 1: Clonar el Repositorio
```bash
# Abre terminal (Command Prompt, PowerShell o Terminal)
git clone https://github.com/tamarindo99/social-service-projects.git
cd social-service-projects
```

### Paso 2: Instalar Python
Para Windows:
- Descarga Python desde python.org
- Ejecuta el instalador
- IMPORTANTE: Marca la opción "Add Python to PATH"
- Sigue las instrucciones del instalador

Para macOS:
```bash
# Opción 1: Usando Homebrew (recomendado)
brew install python

#option 2: Descarga Python desde python.org
```

### Paso 3: Instalar Ollama
Descarga desde ollama.ai
- Ve a https://ollama.ai
- Haz clic en "Download"
- Ejecuta el instalador de Windows
- Sigue las instrucciones

### Paso 4: Verificar Instalación
```bash
# Verificar Python
python --version

# Verificar Ollama
ollama --version
```

### Paso 5: Descargar Modelo de IA
```bash
# Descargar el modelo (esto puede tomar varios minutos)
ollama pull llama2
# o si quieres un modelo más pequeño
ollama pull tinyllama
```

### Paso 6: Crear Entorno Virtual (Recomendado)
```bash
# Crear entorno virtual
python -m venv venv
```

Activar entorno virtual
```bash
# Windows (Command Prompt):
venv\Scripts\activate

# Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# macOS/Linux:
source venv/bin/activate
```

### Paso 7: Instalar Dependencias de Python
```bash
# Instalar todas las dependencias
pip install -r requirements.txt

# Si no hay requirements.txt, instalar manualmente:
pip install pytesseract PyPDF2 pdf2image pandas openpyxl
```

### Paso 8: Instalar Tesseract OCR
Para Windows:
- Descarga Tesseract desde: https://github.com/UB-Mannheim/tesseract/wiki
  - El que instalaras se encontrara de la siguiente forma:<br>
    **The latest installers can be downloaded here:<br>
      tesseract-ocr-w64-setup-5.5.0.20241111.exe (64 bit)**
  - Si lo quieres usar para texto en español, en la parte de la instalacion donde diga seleccion de componentes, as click en el signo de mas, donde diga **additional language data** y seleciona el lenguae español (funciona para cualquier lenguage)
- Sigue las instrucciones del instalador

Para macOS:
```bash
brew install tesseract
brew install tesseract-lang  # Para español
```

## 🖥️ Uso de los Scripts
Script 1: Extraer Números de Control
```bash
# Modo interactivo
python rename_control_number.py

# Modo con parámetros
python rename_control_number.py --directory "ruta/a/tus/pdfs" --threads 4

# Modo sin renombrar archivos
python rename_control_number.py --no-rename

# Ayuda
python rename_control_number.py --help
```

Script 2: Extraer Números de Control y Acta
```bash
# Usando IA (recomendado)
python rename_numero_acta.py --directory "ruta/a/tus/pdfs"

# Usando solo patrones (sin IA)
python rename_numero_acta.py --no-ai

# Con modelo específico
python rename_numero_acta.py --model "tinyllama"
```

Script 3: Extraer Información Completa a Excel
```bash
# Procesar todos los PDFs en un directorio
python pdf_to_excel.py --directory "ruta/a/tus/pdfs"

# Con más hilos para procesamiento más rápido
python pdf_to_excel.py --threads 4

# Verbose mode para ver más detalles
python pdf_to_excel.py --verbose
```
