import pytesseract
from pdf2image import convert_from_path
import PyPDF2
import re
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import pandas as pd
import cv2
from typing import Dict, List, Tuple, Optional, Any
import logging
from dataclasses import dataclass
import argparse
import json
import subprocess
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('file_renaming.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class ExtractionResult:
    """Data class to store extraction results"""
    file_name: str
    control_number: str = ""
    acta_number: str = ""
    error: Optional[str] = None
    new_file_name: str = ""

class PatternManager:
    """Manages regex patterns for control number and acta extraction"""
    
    def __init__(self):
        self.control_patterns = self._get_control_patterns()
        self.acta_patterns = self._get_acta_patterns()
    
    def _get_control_patterns(self):
        return [
            r'\t(\d{6,8})(?=\s|$)',
            r'No\. control\s*(\d{6,8})',
            r'control\s*(\d{6,8})',
            r'control:\s*(\d{6,8})',
            r'control\D*(\d{6,8})',
            r'control.*?(\d{6,8})(?=\s|$)',
            r'^(\d{6,8})\t',
            r'No\. control\s*:?\s*[\|\s]*(\d{6,8})(?:\s*[\|\]\s]|$)',
            r'No\. control\s*:?\s*[\|\s]*(\d{6,8})',
            r'control\s*:\s*[\|\s]*(\d{6,8})',
            r'control\s*:?\s*[\|\s]*(\d{6,8})(?=\s*[\|\]\]|$)',
            r'control\s*:\s*[\|\s]*(\d{6,8})\s*[\|\]]',
            r'No\. control\s*:\s*[\|\s]*(\d{6,8})\s*[\|\]]?',
            r'Nombre del prestado:\s*[A-ZÁÉÍÓÚÑ\s]+?(\d{6,8})(?=\s|$)',
            r'Nombre del prestador:\s*\[[A-ZÁÉÍÓÚÑ\s]+?No\. control:\s*(\d{6,8})',
            r'No\. control:\s*(\d{6,8})(?=\s*Programa:)',
            r'No\. contro!\s*:\s*(\d{6,8})',
            r'No\. controk\s*\[\s*(\d{6,8})\s*\]',
            r'No\. controk\s*\[(\d{6,8})\]',
            r'\[No\. controk\s*\[(\d{6,8})\]',
            r'No\. contro!\s*:\s*\[\_\s*(\d{6,8})',
            r'No\. contro!\s*:\s*\[_\s*(\d{6,8})',
            r'No\. contro!\s*:\s*\[\s*_\s*(\d{6,8})',
            r'No,\s*contro!\s*:\s*(\d{6,8})',
            r'No,\s*contro!\s*:\s*(\d{6,8})(?=\s*Programa)',
            r'No,\s*contro!\s*:\s*(\d{6,8})(?=\s*\n)',
            r'\[\s*(\d{6,8})\s*\d*\s*\]',
            r'\[\s*(\d{6,8})\s*7\s*\]',
            r'^\[\s*(\d{6,8})\s*',
            r'No,\s*conirol:\s*I\s*(\d{6,8})',
            r'No,\s*conirol:\s*I\s*(\d{6,8})\s*\|',
            r'No,\s*conirol:\s*[I|l]\s*(\d{6,8})',
            r'No\.\s*controf:\s*\[(\d{6,8})\s*_\]',
            r'No\.\s*controf:\s*\[\s*(\d{6,8})\s*_\]',
            r'No\.\s*controf:\s*\[(\d{6,8})\s*',
        ]
    
    def _get_acta_patterns(self):
        return [
            # Patrones básicos para formato 3918/2020
            r'\b(\d{4}/\d{4})\b',
            r'ACTA\s*[:\s]*(\d{4}/\d{4})',
            r'Acta\s*[:\s]*(\d{4}/\d{4})',
            r'acta\s*[:\s]*(\d{4}/\d{4})',
            r'No\.?\s*Acta\s*[:\s]*(\d{4}/\d{4})',
            r'No\.?\s*acta\s*[:\s]*(\d{4}/\d{4})',
            
            # Patrones con diferentes separadores
            r'ACTA\s*(\d{4}/\d{4})',
            r'Acta\s*(\d{4}/\d{4})',
            r'ACTA\s*[Nn]°\s*(\d{4}/\d{4})',
            r'Acta\s*[Nn]°\s*(\d{4}/\d{4})',
            
            # Patrones con contexto adicional
            r'ACTA\s*[:\s]*No\.?\s*(\d{4}/\d{4})',
            r'Acta\s*[:\s]*No\.?\s*(\d{4}/\d{4})',
            r'ACTA\s*No\.\s*(\d{4}/\d{4})',
            r'Acta\s*No\.\s*(\d{4}/\d{4})',
            
            # Patrones para texto OCR con errores comunes
            r'ACTA\s*[:\s]*(\d{3,5}\s*/\s*\d{3,5})',
            r'Acta\s*[:\s]*(\d{3,5}\s*/\s*\d{3,5})',
            r'ACTA\s*(\d{3,5}\s*/\s*\d{3,5})',
            r'Acta\s*(\d{3,5}\s*/\s*\d{3,5})',
            
            # Patrones más flexibles para diferentes formatos
            r'\bACTA\s*[Nn]?[°º]?\s*[:\-]?\s*(\d{4}/\d{4})\b',
            r'\bActa\s*[Nn]?[°º]?\s*[:\-]?\s*(\d{4}/\d{4})\b',
            r'\bACTA\s+(\d{4}/\d{4})\b',
            r'\bActa\s+(\d{4}/\d{4})\b',
            
            # Patrones que buscan el formato numérico en cualquier contexto
            r'(?<!\d)(\d{4}/\d{4})(?!\d)',
            r'\s(\d{4}/\d{4})\s',
            
            # Patrones para casos donde ACTA puede estar mal reconocida por OCR
            r'[Aa][Cc][Tt][Aa]\s*[:\s]*(\d{4}/\d{4})',
            r'[Aa]CT[Aa]\s*[:\s]*(\d{4}/\d{4})',
        ]

class OllamaExtractionManager:
    """Uses Ollama with local models for AI-powered extraction"""
    
    def __init__(self, model: str = "llama2", timeout: int = 120):
        self.model = model
        self.timeout = timeout
        self.pattern_manager = PatternManager()
        self._check_ollama_installation()
    
    def _check_ollama_installation(self):
        """Check if Ollama is installed and available"""
        try:
            result = subprocess.run(['ollama', '--version'], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode != 0:
                logger.warning("Ollama not found in PATH. Please install Ollama from https://ollama.ai/")
                self._install_ollama()
            else:
                logger.info(f"Ollama found: {result.stdout.strip()}")
                self._ensure_model_available()
                
        except (subprocess.TimeoutExpired, FileNotFoundError):
            logger.warning("Ollama not found. Attempting to install...")
            self._install_ollama()
    
    def _install_ollama(self):
        """Attempt to install Ollama"""
        try:
            logger.info("Installing Ollama...")
            if sys.platform == "win32":
                subprocess.run(['powershell', '-c', 'iwr -useb https://ollama.ai/install.ps1 | iex'], 
                             check=True)
            else:
                subprocess.run(['curl', '-fsSL', 'https://ollama.ai/install.sh', '|', 'sh'], 
                             check=True, shell=True)
            logger.info("Ollama installed successfully")
            self._ensure_model_available()
        except Exception as e:
            logger.error(f"Failed to install Ollama: {e}")
            logger.info("Please install Ollama manually from https://ollama.ai/")
    
    def _ensure_model_available(self):
        """Ensure the required model is available"""
        try:
            result = subprocess.run(['ollama', 'list'], 
                                  capture_output=True, text=True, timeout=30)
            
            if self.model not in result.stdout:
                logger.info(f"Downloading model: {self.model}")
                subprocess.run(['ollama', 'pull', self.model], 
                             check=True, timeout=300)
                logger.info(f"Model {self.model} downloaded successfully")
            else:
                logger.info(f"Model {self.model} is available")
                
        except Exception as e:
            logger.error(f"Error ensuring model availability: {e}")
    
    def extract_control_and_acta_numbers(self, text: str) -> Tuple[str, str]:
        """Extract control and acta numbers using Ollama LLM with fallback to patterns"""
        
        # Primero intentar con patrones (más rápido)
        control_number = self._extract_with_patterns(text, "control")
        acta_number = self._extract_with_patterns(text, "acta")
        
        # Si encontramos ambos con patrones, retornar inmediatamente
        if control_number and acta_number:
            logger.info(f"Found both numbers with patterns: Control={control_number}, Acta={acta_number}")
            return control_number, acta_number
        
        # Si faltan, usar Ollama
        cleaned_text = self._preprocess_text(text)
        
        if len(cleaned_text) < 20:
            # Si el texto es muy corto, usar solo patrones
            return control_number, acta_number
        
        # Usar Ollama para extracción inteligente
        prompt = self._create_extraction_prompt(cleaned_text)
        
        try:
            result = self._query_ollama(prompt)
            ollama_control, ollama_acta = self._parse_ollama_response(result)
            
            # Usar los resultados de Ollama si los patrones no encontraron nada
            control_number = control_number or ollama_control
            acta_number = acta_number or ollama_acta
            
            return control_number, acta_number
            
        except Exception as e:
            logger.error(f"Ollama extraction failed: {e}")
            return control_number, acta_number
    
    def _extract_with_patterns(self, text: str, number_type: str) -> str:
        """Extract numbers using regex patterns"""
        if number_type == "control":
            patterns = self.pattern_manager.control_patterns
        else:  # "acta"
            patterns = self.pattern_manager.acta_patterns
        
        for pattern in patterns:
            try:
                matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
                if matches:
                    number = matches[0].strip()
                    
                    if number_type == "control":
                        if number.isdigit() and 6 <= len(number) <= 8:
                            return number
                    else:  # acta
                        if re.match(r'^\d{3,5}/\d{3,5}$', number):
                            parts = number.split('/')
                            if len(parts) == 2:
                                left = parts[0].zfill(4)
                                right = parts[1].zfill(4)
                                return f"{left}/{right}"
            except Exception as e:
                logger.debug(f"{number_type.capitalize()} pattern failed: {pattern} - {e}")
                continue
        
        return ""
    
    def _preprocess_text(self, text: str) -> str:
        """Clean and preprocess the extracted text"""
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[\[\]_\|]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        # Mantener más texto para mejor análisis
        if len(text) > 2000:
            text = text[:2000] + "..."
            
        return text.strip()
    
    def _create_extraction_prompt(self, text: str) -> str:
        """Create optimized prompt for control and acta number extraction"""
        return f"""
Eres un asistente especializado en extraer NÚMEROS DE CONTROL y NÚMEROS DE ACTA de documentos académicos mexicanos.

INSTRUCCIONES CRÍTICAS:
1. Busca DOS elementos:
   a) Número de control del estudiante (típicamente 6-8 dígitos)
   b) Número de acta (formato: XXXX/XXXX, ejemplo: 3918/2020)
2. Los números de control pueden aparecer como: "Número de control", "No. control", "Control", "Matrícula"
3. Los números de acta pueden aparecer como: "ACTA", "Acta", "No. Acta", "Número de acta"
4. Si encuentras múltiples números, elige los que parezcan ser el número de control y el número de acta
5. Devuelve SOLO los números en este formato exacto: CONTROL:12345678|ACTA:3918/2020
6. Si no encuentras uno de los números, usa "NO_ENCONTRADO"

TEXTO DEL DOCUMENTO:
{text}

RESPONDE SOLO CON EL FORMATO: CONTROL:numero|ACTA:numero
Ejemplo: CONTROL:12345678|ACTA:3918/2020
"""
    
    def _query_ollama(self, prompt: str) -> str:
        """Query Ollama with the given prompt"""
        try:
            result = subprocess.run([
                'ollama', 'run', self.model, prompt
            ], capture_output=True, text=True, timeout=self.timeout)
            
            if result.returncode == 0:
                return result.stdout.strip()
            else:
                logger.error(f"Ollama command failed: {result.stderr}")
                return ""
                
        except subprocess.TimeoutExpired:
            logger.error(f"Ollama query timed out after {self.timeout} seconds")
            return ""
        except Exception as e:
            logger.error(f"Error querying Ollama: {e}")
            return ""
    
    def _parse_ollama_response(self, response: str) -> Tuple[str, str]:
        """Parse Ollama response and extract control and acta numbers"""
        try:
            response = response.strip()
            
            # Buscar el formato CONTROL:xxx|ACTA:yyy
            control_match = re.search(r'CONTROL:(\d{6,8}|NO_ENCONTRADO)', response, re.IGNORECASE)
            acta_match = re.search(r'ACTA:(\d{3,5}/\d{3,5}|NO_ENCONTRADO)', response, re.IGNORECASE)
            
            control_number = ""
            acta_number = ""
            
            if control_match and control_match.group(1).upper() != "NO_ENCONTRADO":
                control_number = control_match.group(1)
            
            if acta_match and acta_match.group(1).upper() != "NO_ENCONTRADO":
                acta_number = acta_match.group(1)
                # Normalizar formato acta
                if '/' in acta_number:
                    parts = acta_number.split('/')
                    if len(parts) == 2:
                        left = parts[0].zfill(4)
                        right = parts[1].zfill(4)
                        acta_number = f"{left}/{right}"
            
            return control_number, acta_number
                
        except Exception as e:
            logger.error(f"Error parsing Ollama response: {e}")
            return "", ""

class FileProcessor:
    """Main class for file processing and renaming operations"""
    
    def __init__(self, max_threads: int = 2, ollama_model: str = "llama2", use_ai: bool = True):
        self.max_threads = max_threads
        self.use_ai = use_ai
        self.ollama_extractor = OllamaExtractionManager(model=ollama_model) if use_ai else None
        self.pattern_manager = PatternManager() if not use_ai else None
        self.stats = {
            'total_files': 0,
            'successful': 0,
            'failed': 0,
            'renamed': 0,
            'processing_time': 0
        }
    
    def calculate_optimal_threads(self, num_files: int) -> int:
        """Calculate optimal number of threads based on available files"""
        optimal_threads = min(num_files, self.max_threads)
        return max(1, optimal_threads)
    
    def detect_pdf_type(self, pdf_path: Path) -> str:
        """Detects whether the PDF is text-based or scanned"""
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                page = reader.pages[0]
                text = page.extract_text()
                
                if len(text.strip()) < 50:
                    return "scanned"
                else:
                    return "text"
        except Exception as e:
            logger.warning(f"Could not detect PDF type for {pdf_path}: {e}")
            return "scanned"
    
    def pdf_to_text(self, pdf_path: Path) -> str:
        """Extracts text from text-based PDFs using PyPDF2"""
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            logger.error(f"Error extracting text from PDF {pdf_path}: {e}")
            return ""
    
    def pdf_to_text_ocr(self, pdf_path: Path) -> str:
        """Converts scanned PDF to text using OCR"""
        text = ""
        try:
            images = convert_from_path(pdf_path)
            
            for i, image in enumerate(images):
                page_text = pytesseract.image_to_string(image, lang='spa')
                if page_text.strip():
                    text += f"\n--- Page {i+1} ---\n"
                    text += page_text
            
            return text
        except Exception as e:
            logger.error(f"Error in OCR for {pdf_path}: {e}")
            return ""
    
    def pdf_to_text_advanced(self, pdf_path: Path) -> str:
        """Extracts text from both text-based and scanned PDFs"""
        pdf_type = self.detect_pdf_type(pdf_path)
        
        if pdf_type == "text":
            return self.pdf_to_text(pdf_path)
        else:
            return self.pdf_to_text_ocr(pdf_path)
    
    def extract_numbers(self, text: str) -> Tuple[str, str]:
        """Extract control and acta numbers from text"""
        if self.use_ai and self.ollama_extractor:
            return self.ollama_extractor.extract_control_and_acta_numbers(text)
        else:
            # Usar solo patrones
            control_number = ""
            acta_number = ""
            
            for pattern in self.pattern_manager.control_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
                if matches:
                    control_number = matches[0].strip()
                    if control_number.isdigit() and 6 <= len(control_number) <= 8:
                        break
            
            for pattern in self.pattern_manager.acta_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
                if matches:
                    acta_number = matches[0].strip()
                    if re.match(r'^\d{3,5}/\d{3,5}$', acta_number):
                        parts = acta_number.split('/')
                        if len(parts) == 2:
                            left = parts[0].zfill(4)
                            right = parts[1].zfill(4)
                            acta_number = f"{left}/{right}"
                        break
            
            return control_number, acta_number
    
    def generate_new_filename(self, original_name: str, control_number: str, acta_number: str) -> str:
        """Generate new filename in format ALSS {control}_{acta}{extension}"""
        if not control_number or not acta_number:
            return original_name  # No cambiar si faltan números
        
        extension = Path(original_name).suffix
        # Reemplazar / por - en el número de acta para nombre de archivo
        acta_filename = acta_number.replace('/', '-')
        new_name = f"ALSS {control_number}_{acta_filename}"
        
        # Verificar si el nombre ya existe para evitar sobreescritura
        counter = 1
        final_name = new_name
        original_path = Path(original_name).parent
        
        while original_path.joinpath(final_name).exists():
            final_name = f"ALSS {control_number}_{acta_filename}_{counter}"
            counter += 1
        
        return final_name
    
    def rename_file(self, original_path: Path, new_name: str) -> bool:
        """Rename file safely"""
        try:
            if new_name == original_path.name:
                return True  # No need to rename
                
            new_path = original_path.parent / new_name
            original_path.rename(new_path)
            logger.info(f"Renamed: {original_path.name} -> {new_name}")
            return True
        except Exception as e:
            logger.error(f"Error renaming {original_path.name} to {new_name}: {e}")
            return False
    
    def process_single_file(self, file_path: Path) -> ExtractionResult:
        """Process a single file and return extraction result"""
        start_time = time.time()
        
        try:
            # Extraer texto según el tipo de archivo
            if file_path.suffix.lower() == '.pdf':
                extracted_text = self.pdf_to_text_advanced(file_path)
            else:
                return ExtractionResult(
                    file_name=file_path.name,
                    error=f"Unsupported file type: {file_path.suffix}"
                )
            
            if not extracted_text.strip():
                return ExtractionResult(
                    file_name=file_path.name,
                    error="No text extracted"
                )
            
            # Extraer números de control y acta
            control_number, acta_number = self.extract_numbers(extracted_text)
            
            # Generar nuevo nombre de archivo
            new_file_name = self.generate_new_filename(file_path.name, control_number, acta_number)
            
            processing_time = time.time() - start_time
            logger.debug(f"Processed {file_path.name} in {processing_time:.2f}s - Control: {control_number}, Acta: {acta_number}")
            
            return ExtractionResult(
                file_name=file_path.name,
                control_number=control_number,
                acta_number=acta_number,
                new_file_name=new_file_name
            )
            
        except Exception as e:
            logger.error(f"Error processing {file_path.name}: {e}")
            return ExtractionResult(
                file_name=file_path.name,
                error=str(e)
            )
    
    def process_files_in_directory(self, directory: Path, rename_files: bool = True) -> List[ExtractionResult]:
        """Process all PDF files in a directory"""
        pdf_files = list(directory.glob("*.pdf"))
        
        if not pdf_files:
            logger.warning(f"No PDF files found in directory: {directory}")
            return []
        
        optimal_threads = self.calculate_optimal_threads(len(pdf_files))
        results = []
        
        logger.info(f"Processing {len(pdf_files)} PDFs in {directory} using {optimal_threads} threads")
        logger.info(f"Using {'AI (Ollama)' if self.use_ai else 'Pattern-based'} extraction")
        
        # Primero: extraer información de todos los archivos
        with ThreadPoolExecutor(max_workers=optimal_threads) as executor:
            future_to_file = {
                executor.submit(self.process_single_file, file_path): file_path 
                for file_path in pdf_files
            }
            
            for future in as_completed(future_to_file):
                file_path = future_to_file[future]
                try:
                    result = future.result()
                    results.append(result)
                    
                    if result.error or not result.control_number or not result.acta_number:
                        logger.warning(f"Failed to process {file_path.name}: {result.error or 'Missing numbers'}")
                        self.stats['failed'] += 1
                    else:
                        logger.info(f"Successfully processed {file_path.name} - Control: {result.control_number}, Acta: {result.acta_number}")
                        self.stats['successful'] += 1
                        
                except Exception as e:
                    logger.error(f"Unexpected error processing {file_path.name}: {e}")
                    results.append(ExtractionResult(file_name=file_path.name, error=str(e)))
                    self.stats['failed'] += 1
        
        # Segundo: renombrar archivos (si se solicita)
        if rename_files:
            renamed_count = 0
            for result in results:
                if result.control_number and result.acta_number and result.new_file_name:
                    original_path = directory / result.file_name
                    if original_path.exists():
                        if self.rename_file(original_path, result.new_file_name):
                            renamed_count += 1
                            result.file_name = result.new_file_name  # Actualizar el nombre en el resultado
            
            self.stats['renamed'] = renamed_count
            logger.info(f"Renamed {renamed_count} files")
        
        self.stats['total_files'] += len(pdf_files)
        return results
    
    def results_to_dataframe(self, results: List[ExtractionResult]) -> pd.DataFrame:
        """Convert extraction results to pandas DataFrame"""
        data = []
        for result in results:
            data.append([
                result.file_name,
                result.control_number,
                result.acta_number,
                result.new_file_name,
                result.error or ""
            ])
        
        return pd.DataFrame(data, columns=[
            'Original File Name', 'Control Number', 'Acta Number', 'New File Name', 'Error'
        ])
    
    def create_excel_report(self, results: List[ExtractionResult], filename: str) -> str:
        """Create Excel file from extraction results"""
        try:
            df = self.results_to_dataframe(results)
            
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                df.to_excel(writer, index=False, sheet_name='Control & Acta Numbers')
                
                worksheet = writer.sheets['Control & Acta Numbers']
                for column in worksheet.columns:
                    max_length = 0
                    column_letter = column[0].column_letter
                    for cell in column:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(str(cell.value))
                        except:
                            pass
                    adjusted_width = min(max_length + 2, 50)
                    worksheet.column_dimensions[column_letter].width = adjusted_width
            
            return f"✅ Excel report created: {filename} (Total records: {len(results)})"
            
        except Exception as e:
            error_msg = f"❌ Error creating Excel file: {e}"
            logger.error(error_msg)
            return error_msg
    
    def process_all_subdirectories(self, main_directory: Path, rename_files: bool = True) -> Dict[str, List[ExtractionResult]]:
        """Process all subdirectories in the main directory"""
        if not main_directory.exists():
            raise FileNotFoundError(f"Directory '{main_directory}' does not exist")
        
        subdirectories = [main_directory] + [d for d in main_directory.rglob('*') if d.is_dir()]
        all_results = {}
        
        logger.info(f"Found {len(subdirectories)} directories to process")
        
        total_start = time.time()
        
        for subdir in subdirectories:
            logger.info(f"{'='*60}")
            logger.info(f"Processing directory: {subdir}")
            logger.info(f"{'='*60}")
            
            start_time = time.time()
            results = self.process_files_in_directory(subdir, rename_files)

            # Ordenar resultados por número de control
            sorted_results = sorted(results, key=lambda x: x.control_number or "0")
            
            end_time = time.time()
            
            # Crear reporte Excel
            excel_filename = f"{subdir.name}_control_acta_numbers.xlsx"
            result_message = self.create_excel_report(sorted_results, excel_filename)
            logger.info(result_message)
            
            processing_time = end_time - start_time
            logger.info(f"Time for {subdir.name}: {processing_time:.2f} seconds")
            
            # Mostrar estadísticas de este directorio
            successful = sum(1 for r in sorted_results if r.control_number and r.acta_number and not r.error)
            failed = sum(1 for r in sorted_results if not r.control_number or not r.acta_number or r.error)
            logger.info(f"Directory stats: {successful} successful, {failed} failed")
            
            all_results[subdir.name] = sorted_results
        
        total_end = time.time()
        total_time = total_end - total_start
        
        logger.info(f"{'='*60}")
        logger.info(f"COMPLETED: All directories processed in {total_time:.2f} seconds")
        logger.info(f"Total files: {self.stats['total_files']}, "
                   f"Successful: {self.stats['successful']}, "
                   f"Failed: {self.stats['failed']}, "
                   f"Renamed: {self.stats['renamed']}")
        logger.info(f"Extraction method: {'AI (Ollama)' if self.use_ai else 'Pattern-based'}")
        logger.info(f"{'='*60}")
        
        return all_results

def main():
    """Main function with command line argument support"""
    parser = argparse.ArgumentParser(description='Extract control and acta numbers from PDF files and rename them')
    parser.add_argument('--directory', '-d', help='Main folder path containing PDFs')
    parser.add_argument('--threads', '-t', type=int, default=2, help='Number of threads (default: 2)')
    parser.add_argument('--model', '-m', default='llama2', help='Ollama model to use (default: llama2)')
    parser.add_argument('--no-ai', action='store_true', help='Use pattern-based extraction instead of AI')
    parser.add_argument('--no-rename', action='store_true', help='Do not rename files, only extract information')
    parser.add_argument('--verbose', '-v', action='store_true', help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    if args.directory:
        pdf_directory = Path(args.directory)
    else:
        directory_input = input("Enter main folder path: ").strip()
        pdf_directory = Path(directory_input)
    
    if args.threads != 2:
        threads = args.threads
    else:
        try:
            threads_input = input("Enter number of threads (default 2): ").strip()
            threads = int(threads_input) if threads_input else 2
        except ValueError:
            threads = 2
    
    if threads < 1:
        logger.warning("Thread count cannot be less than 1, setting to 1")
        threads = 1
    
    try:
        processor = FileProcessor(max_threads=threads, ollama_model=args.model, use_ai=not args.no_ai)
        rename_files = not args.no_rename
        
        print(f"\nConfiguration:")
        print(f"Directory: {pdf_directory}")
        print(f"Threads: {threads}")
        print(f"Extraction method: {'AI (Ollama)' if not args.no_ai else 'Pattern-based'}")
        if not args.no_ai:
            print(f"AI Model: {args.model}")
        print(f"File Renaming: {'ENABLED' if rename_files else 'DISABLED'}")
        print(f"{'='*60}")
        
        confirm = input("Proceed with processing? (y/n): ").strip().lower()
        if confirm not in ['y', 'yes']:
            print("Processing cancelled.")
            return 0
        
        results = processor.process_all_subdirectories(pdf_directory, rename_files)
        
        print("\n" + "="*60)
        print("PROCESSING SUMMARY")
        print("="*60)
        print(f"Total directories processed: {len(results)}")
        print(f"Total PDF files processed: {processor.stats['total_files']}")
        print(f"Successfully extracted: {processor.stats['successful']}")
        print(f"Failed: {processor.stats['failed']}")
        print(f"Files renamed: {processor.stats['renamed']}")
        print(f"Extraction method: {'AI (Ollama)' if not args.no_ai else 'Pattern-based'}")
        if not args.no_ai:
            print(f"AI Model used: {args.model}")
        
        # Mostrar ejemplos de archivos renombrados
        print("\nExamples of renamed files:")
        example_count = 0
        for directory_results in results.values():
            for result in directory_results:
                if result.control_number and result.acta_number and not result.error:
                    print(f"  {result.file_name} → {result.new_file_name}")
                    example_count += 1
                    if example_count >= 5:
                        break
            if example_count >= 5:
                break
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
