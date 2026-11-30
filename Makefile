RED='\033[1;31m'
GREEN='\033[1;32m'
CYAN='\033[1;36m'
NOCOLOR='\033[0m'

# Use Bash if it's available and fall back to plain sh
ifeq (, $(shell which bash))
SHELL = /bin/sh
else
SHELL = /bin/bash
endif

SYSTEM_NAME := $(shell uname)
SYSTEM_ARCHITECTURE := $(shell uname -m)
MAMBA_VERSION := 25.3.0-3
MAMBA_INSTALL_SCRIPT := Miniforge3-$(SYSTEM_NAME)-$(SYSTEM_ARCHITECTURE).sh
MAMBA_ENV_NAME := osmsplat

PACKAGE_FOLDER := src/osmsplat

#
# Conda/Mamba environment
#

# HELP: install-mamba: [Mamba] Install Mamba on a fresh environment
.PHONY: install-mamba
install-mamba:
	@echo "🏗  Installing Mamba..."
	@curl -L -O "https://github.com/conda-forge/miniforge/releases/download/$(MAMBA_VERSION)/$(MAMBA_INSTALL_SCRIPT)"
	@chmod +x "$(MAMBA_INSTALL_SCRIPT)"
	@./$(MAMBA_INSTALL_SCRIPT)
	@rm "$(MAMBA_INSTALL_SCRIPT)"

# HELP: create-mamba-env-macos: [Mamba] Create new Mamba environment for macOS
.PHONY: create-mamba-env-macos
create-mamba-env-macos:
ifeq ($(SYSTEM_NAME), Darwin)
	@echo -e $(RED)"⚠️  WARNING!"$(NOCOLOR)" This Makefile target may fail on macOS. In such case, please run this command manually:"
	@echo ""
	@echo "    $$ mamba env create -f environment.yml -n \"$(MAMBA_ENV_NAME)\""
	@echo ""
endif
	@mamba env create -f environment.yml -n "$(MAMBA_ENV_NAME)"
	@echo -e $(GREEN)"✅ Mamba env created! ✅"$(NOCOLOR)
	@echo "🏗 Installing pip dependencies..."
	@mamba run -n "$(MAMBA_ENV_NAME)" pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
	@mamba run -n "$(MAMBA_ENV_NAME)" pip install gsplat==1.5.3 --index-url https://docs.gsplat.studio/whl/pt24cu124 --extra-index-url https://pypi.org/simple
	@mamba run -n "$(MAMBA_ENV_NAME)" pip install -e ".[dev,viewer,data]"
	@echo -e $(GREEN)"✅ Done! All dependencies installed in the $(MAMBA_ENV_NAME) mamba environment. ✅"$(NOCOLOR)

# HELP: create-mamba-env: [Mamba] Create new Mamba environment
.PHONY: create-mamba-env
create-mamba-env:
ifeq ($(SYSTEM_NAME), Darwin)
	@echo -e $(RED)"⚠️  WARNING!"$(NOCOLOR)" This Makefile target may fail on macOS. In such case, please run this command manually:"
	@echo ""
	@echo "    $$ mamba env create -f environment.yml -n \"$(MAMBA_ENV_NAME)\""
	@echo "    $$ mamba run -n \"$(MAMBA_ENV_NAME)\" pip install -e \".[dev,viewer,data]\""
	@echo ""
endif
	@mamba env create -f environment.yml -n "$(MAMBA_ENV_NAME)"
	@echo -e $(GREEN)"✅ Mamba env created! ✅"$(NOCOLOR)
	@echo "🏗 Installing pip dependencies..."
	@mamba run -n "$(MAMBA_ENV_NAME)" pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
	@mamba run -n "$(MAMBA_ENV_NAME)" pip install gsplat==1.5.3 --index-url https://docs.gsplat.studio/whl/pt24cu124 --extra-index-url https://pypi.org/simple
	@mamba run -n "$(MAMBA_ENV_NAME)" pip install -e ".[dev,viewer,data]"
	@echo -e $(GREEN)"✅ Done! All dependencies installed in the $(MAMBA_ENV_NAME) mamba environment. ✅"$(NOCOLOR)

# HELP: create-mamba-env-cu128: [Mamba] Create new Mamba environment for RTX 50 series / Blackwell GPUs (CUDA 12.8, gsplat built from source)
.PHONY: create-mamba-env-cu128
create-mamba-env-cu128:
	@mamba env create -f environment-cu128.yml -n "$(MAMBA_ENV_NAME)"
	@echo -e $(GREEN)"✅ Mamba env created! ✅"$(NOCOLOR)
	@echo "🏗 Installing pip dependencies (gsplat is compiled from source, this takes a few minutes)..."
	@mamba run -n "$(MAMBA_ENV_NAME)" pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
	@mamba run -n "$(MAMBA_ENV_NAME)" bash -c 'export CUDA_HOME=$$CONDA_PREFIX CPATH=$$CONDA_PREFIX/targets/x86_64-linux/include LIBRARY_PATH=$$CONDA_PREFIX/targets/x86_64-linux/lib TORCH_CUDA_ARCH_LIST=12.0 && pip install gsplat==1.5.3 --no-binary gsplat --no-build-isolation --no-cache-dir'
	@mamba run -n "$(MAMBA_ENV_NAME)" pip install -e ".[dev,viewer,data]"
	@echo -e $(GREEN)"✅ Done! All dependencies installed in the $(MAMBA_ENV_NAME) mamba environment. ✅"$(NOCOLOR)

# HELP: update-mamba-env: [Mamba] Update existing Mamba environment
.PHONY: update-mamba-env
update-mamba-env:
ifeq ($(SYSTEM_NAME), Darwin)
	@echo -e $(RED)"⚠️  WARNING!"$(NOCOLOR)" This Makefile target may fail on macOS. In such case, please run this command manually:"
	@echo ""
	@echo "    $$ mamba env update -f environment.yml -n \"$(MAMBA_ENV_NAME)\" --prune"
	@echo "    $$ mamba run -n \"$(MAMBA_ENV_NAME)\" pip install -e \".[dev,viewer,data]\""
	@echo ""
endif
	@mamba env update -f environment.yml -n "$(MAMBA_ENV_NAME)" --prune
	@echo -e $(GREEN)"✅ Mamba env updated! ✅"$(NOCOLOR)
	@echo "🏗 Installing pip dependencies..."
	@mamba run -n "$(MAMBA_ENV_NAME)" pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
	@mamba run -n "$(MAMBA_ENV_NAME)" pip install gsplat==1.5.3 --index-url https://docs.gsplat.studio/whl/pt24cu124 --extra-index-url https://pypi.org/simple
	@mamba run -n "$(MAMBA_ENV_NAME)" pip install -e ".[dev,viewer,data]"
	@echo -e $(GREEN)"✅ Done! All dependencies installed in the $(MAMBA_ENV_NAME) mamba environment. ✅"$(NOCOLOR)

# HELP: verify-mamba-env: [Mamba] Verify existing Mamba environment
.PHONY: verify-mamba-env
verify-mamba-env:
	@echo "❓ Verifying Mamba environment..."
	@python -c "import torch; print('PyTorch Version:', torch.__version__); print('CUDA Available:', torch.cuda.is_available()); print('CUDA Version:', torch.version.cuda); print('CUDA Device Count:', torch.cuda.device_count())"

#
# Static Analysis
#

# HELP: static-analysis: [Static Analysis] Run all tools for static analysis
.PHONY: static-analysis
static-analysis: absolute-imports newline.1 black newline.2 isort newline.3 ruff

# HELP: absolute-imports: [Static Analysis] Check if all imports are absolute
.PHONY: absolute-imports
absolute-imports:
	@echo "🚀 Checking if all imports are absolute..."
	@# Look for any code lines starting with "from ." in any Python file (recursively in current directory)
	@if grep -r -E "^from \." --include \*.py ${PACKAGE_FOLDER}; then \
		echo -e $(RED)"❌ Found relative imports!"$(NOCOLOR); \
		exit 1; \
	else \
		echo -e $(GREEN)"Looks good! 🎉"$(NOCOLOR); \
	fi

# HELP: black: [Static Analysis] Run Black
.PHONY: black
black:
	@echo "🚀 Running Black..."
	black --check --diff --config pyproject.toml ${PACKAGE_FOLDER} scripts tests
	@echo -e $(GREEN)"Looks good! 🎉"$(NOCOLOR)

# HELP: isort: [Static Analysis] Run isort
.PHONY: isort
isort:
	@echo "🚀 Running isort..."
	isort ${PACKAGE_FOLDER} scripts tests -c --settings-path pyproject.toml
	@echo -e $(GREEN)"Looks good! 🎉"$(NOCOLOR)

# HELP: ruff: [Static Analysis] Run ruff (pyflakes-style checks)
.PHONY: ruff
ruff:
	@echo "🚀 Running ruff..."
	ruff check ${PACKAGE_FOLDER} scripts tests
	@echo -e $(GREEN)"Looks good! 🎉"$(NOCOLOR)

# HELP: format-code: [Static Analysis] Format code using available formatting tools
.PHONY: format-code
format-code:
	@echo "🚀 Formatting code..."
	isort ${PACKAGE_FOLDER} scripts tests --settings-path pyproject.toml
	black --config pyproject.toml ${PACKAGE_FOLDER} scripts tests
	ruff check --fix ${PACKAGE_FOLDER} scripts tests
	@echo -e $(GREEN)"Done! ✅"$(NOCOLOR)

#
# Unit & Integration Tests
#

# HELP: unit-tests: [Tests] Run unit tests
.PHONY: unit-tests
unit-tests:
	@echo "🚀 Running unit tests..."
	python -m pytest --verbose \
		--timeout=600 \
		--durations=10 \
		--durations-min=5.0 \
		--strict-markers \
		--junit-xml test-reports/unit-tests/results.xml \
		tests/unit

# HELP: integration-tests: [Tests] Run integration tests
.PHONY: integration-tests
integration-tests:
	@echo "🚀 Running integration tests..."
	python -m pytest --verbose \
		--timeout=600 \
		--durations=10 \
		--durations-min=5.0 \
		--strict-markers \
		--junit-xml test-reports/integration-tests/results.xml \
		tests/integration

#
# Miscellaneous
#

# HELP: help: [Other] Help
.PHONY: help
help:
	@echo "🧑‍💻 Available commands:"
	@sed -n 's/^# HELP://p' ${MAKEFILE_LIST} | column -t -s ':' | sed -e 's/^/ - make/'

.PHONY: newline%
newline%:
	@echo ""
