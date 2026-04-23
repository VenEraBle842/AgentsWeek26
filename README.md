# Shopping Assistant Multi-Agent System
## Installation and Setup
1. **Clone the repository** and navigate to its root directory.
2. **Create a virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # For Linux/macOS
# or
venv\Scripts\activate     # For Windows
```
3. **Install dependencies**:
```bash
pip install -r requirements.txt
```
4. **Configure environment variables**:
Create an `.env` file in the root of the project and add your credentials:
```text
YANDEX_API_KEY=your_key
YANDEX_FOLDER_ID=your_folder_id
```
## Running tests
To verify the functionality of all modules, use the built-in `unittest` tool. Run the following command from the root directory of the project:
```bash
python -m unittest discover -s tests -p "tests*.py"
```
This command will automatically find all files starting with tests inside the tests directory and execute the checks contained within them.