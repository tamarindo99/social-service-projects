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
    error: Optional[str] = None
    new_file_name: str = ""

class OllamaExtractionManager:
    """Uses Ollama with local models - completely free and local"""
    
    def __init__(self, model: str = "llama2", timeout: int = 120):
        self.model = model
        self.timeout = timeout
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
    
    def extract_control_number(self, text: str) -> str:
        """Extract control number using Ollama LLM"""
        
        # Clean and preprocess text
        cleaned_text = self._preprocess_text(text)
        
        if len(cleaned_text) < 20:
            return self._fallback_extraction(cleaned_text)
        
        prompt = self._create_extraction_prompt(cleaned_text)
        
        try:
            result = self._query_ollama(prompt)
            return self._parse_ollama_response(result)
            
        except Exception as e:
            logger.error(f"Ollama extraction failed: {e}")
            return self._fallback_extraction(cleaned_text)
    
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
        """Create optimized prompt for control number extraction"""
        return f"""
Eres un asistente especializado en extraer NÚMEROS DE CONTROL de documentos académicos mexicanos.

INSTRUCCIONES CRÍTICAS:
1. Busca ÚNICAMENTE el número de control del estudiante
2. Los números de control típicamente tienen 8-9 dígitos
3. Pueden aparecer como: "Número de control", "No. control", "Control", "Matrícula"
4. Si encuentras múltiples números, elige el que parezca ser el número de control del estudiante
5. Devuelve SOLO el número, sin texto adicional

TEXTO DEL DOCUMENTO:
{text}

RESPONDE SOLO CON EL NÚMERO DE CONTROL. Si no encuentras, responde "NO_ENCONTRADO"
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
    
    def _parse_ollama_response(self, response: str) -> str:
        """Parse Ollama response and extract control number"""
        try:
            # Limpiar la respuesta
            response = response.strip()
            
            # Si la respuesta indica que no se encontró
            if "NO_ENCONTRADO" in response.upper() or "NO ENCONTRADO" in response.upper():
                return ""
            
            # Buscar números de 6-10 dígitos
            numbers = re.findall(r'\b\d{6,10}\b', response)
            
            if numbers:
                # Preferir números de 8-9 dígitos (típicos números de control)
                for num in numbers:
                    if len(num) in [8, 9]:
                        return num
                # Si no hay de 8-9, devolver el primero encontrado
                return numbers[0]
            
            return ""
                
        except Exception as e:
            logger.error(f"Error parsing Ollama response: {e}")
            return ""
    
    def _fallback_extraction(self, text: str) -> str:
        """Fallback extraction using patterns for control numbers"""
        logger.info("Using fallback pattern extraction for control numbers")
        
        # Patrones para números de control
        control_patterns = [
            r'No\.?\s*de\s*control\s*:?\s*(\d{6,9})',
            r'número\s*de\s*control\s*:?\s*(\d{6,9})',
            r'control\s*:?\s*(\d{6,9})',
            r'No\.?\s*control\s*:?\s*(\d{6,9})',
            r'Matr[ií]cula\s*:?\s*(\d{6,9})',
            r'C\.?\s*:?\s*(\d{6,9})',
            r'\b(\d{8,9})\b',  # Números de 8-9 dígitos solos
        ]
        
        for pattern in control_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                control_number = matches[0]
                logger.info(f"Found control number with pattern: {control_number}")
                return control_number
        
        # Buscar cualquier número que parezca ser de control
        all_numbers = re.findall(r'\b\d{6,9}\b', text)
        if all_numbers:
            # Preferir números que empiecen con patrones comunes
            for num in all_numbers:
                if len(num) in [8, 9]:
                    return num
            return all_numbers[0]
        
        return ""

class FileProcessor:
    """Main class for file processing and renaming operations"""
    
    def __init__(self, max_threads: int = 2, ollama_model: str = "llama2"):
        self.max_threads = max_threads
        self.ollama_extractor = OllamaExtractionManager(model=ollama_model)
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
    
    def extract_control_number(self, text: str) -> str:
        """Extract control number from text using Ollama AI"""
        return self.ollama_extractor.extract_control_number(text)
    
    def generate_new_filename(self, original_name: str, control_number: str) -> str:
        """Generate new filename in format CL{control_number}{extension}"""
        if not control_number:
            return original_name  # No cambiar si no hay número de control
        
        extension = Path(original_name).suffix
        new_name = f"CL {control_number}{extension}"
        
        # Verificar si el nombre ya existe para evitar sobreescritura
        counter = 1
        final_name = new_name
        while Path(original_name).parent.joinpath(final_name).exists():
            final_name = f"CL {control_number}_{counter}{extension}"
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
                # Para otros tipos de archivo, podrías añadir soporte aquí
                return ExtractionResult(
                    file_name=file_path.name,
                    error=f"Unsupported file type: {file_path.suffix}"
                )
            
            if not extracted_text.strip():
                return ExtractionResult(
                    file_name=file_path.name,
                    error="No text extracted"
                )
            
            # Extraer número de control usando IA
            control_number = self.extract_control_number(extracted_text)
            
            # Generar nuevo nombre de archivo
            new_file_name = self.generate_new_filename(file_path.name, control_number)
            
            processing_time = time.time() - start_time
            logger.debug(f"Processed {file_path.name} in {processing_time:.2f}s - Control: {control_number}")
            
            return ExtractionResult(
                file_name=file_path.name,
                control_number=control_number,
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
                    
                    if result.error:
                        logger.warning(f"Failed to process {file_path.name}: {result.error}")
                        self.stats['failed'] += 1
                    else:
                        logger.info(f"Successfully processed {file_path.name} - Control: {result.control_number}")
                        self.stats['successful'] += 1
                        
                except Exception as e:
                    logger.error(f"Unexpected error processing {file_path.name}: {e}")
                    results.append(ExtractionResult(file_name=file_path.name, error=str(e)))
                    self.stats['failed'] += 1
        
        # Segundo: renombrar archivos (si se solicita)
        if rename_files:
            renamed_count = 0
            for result in results:
                if result.control_number and result.new_file_name:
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
                result.new_file_name,
                result.error or ""
            ])
        
        return pd.DataFrame(data, columns=[
            'Original File Name', 'Control Number', 'New File Name', 'Error'
        ])
    
    def create_excel_report(self, results: List[ExtractionResult], filename: str) -> str:
        """Create Excel file from extraction results"""
        try:
            df = self.results_to_dataframe(results)
            
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                df.to_excel(writer, index=False, sheet_name='Control Numbers')
                
                worksheet = writer.sheets['Control Numbers']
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
            excel_filename = f"{subdir.name}_control_numbers.xlsx"
            result_message = self.create_excel_report(sorted_results, excel_filename)
            logger.info(result_message)
            
            processing_time = end_time - start_time
            logger.info(f"Time for {subdir.name}: {processing_time:.2f} seconds")
            
            all_results[subdir.name] = sorted_results
        
        total_end = time.time()
        total_time = total_end - total_start
        
        logger.info(f"{'='*60}")
        logger.info(f"COMPLETED: All directories processed in {total_time:.2f} seconds")
        logger.info(f"Total files: {self.stats['total_files']}, "
                   f"Successful: {self.stats['successful']}, "
                   f"Failed: {self.stats['failed']}, "
                   f"Renamed: {self.stats['renamed']}")
        logger.info(f"{'='*60}")
        
        return all_results

def main():
    """Main function with command line argument support"""
    parser = argparse.ArgumentParser(description='Extract control numbers from PDF files and rename them using Ollama AI')
    parser.add_argument('--directory', '-d', help='Main folder path containing PDFs')
    parser.add_argument('--threads', '-t', type=int, default=2, help='Number of threads (default: 2)')
    parser.add_argument('--model', '-m', default='llama2', help='Ollama model to use (default: llama2)')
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
        processor = FileProcessor(max_threads=threads, ollama_model=args.model)
        rename_files = not args.no_rename
        
        print(f"\nConfiguration:")
        print(f"Directory: {pdf_directory}")
        print(f"Threads: {threads}")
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
        print(f"AI Model used: {args.model}")
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
