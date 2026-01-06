# ==============================================================================
# C-Neural-Engine Makefile
# ==============================================================================

# Compiler and flags
CC := gcc
CFLAGS := -Wall -Wextra -O3 -march=native -ffast-math -std=c11
LDFLAGS := -lm

# Directories
SRC_DIR := .
OBJ_DIR := build
BIN_DIR := .

# Source files
CORE_SRCS := nn_core.c
DATA_SRCS := data_loader.c
MAIN_SRCS := main.c

# Object files
CORE_OBJS := $(addprefix $(OBJ_DIR)/, $(CORE_SRCS:.c=.o))
DATA_OBJS := $(addprefix $(OBJ_DIR)/, $(DATA_SRCS:.c=.o))
MAIN_OBJS := $(addprefix $(OBJ_DIR)/, $(MAIN_SRCS:.c=.o))

ALL_OBJS := $(CORE_OBJS) $(DATA_OBJS) $(MAIN_OBJS)

# Target executable
TARGET := ocr-engine

# Legacy target (for backwards compatibility)
NEURAL_TARGET := pocneuralsample
NEURAL_SOURCES := pocneuralsample.c

# ==============================================================================
# Build Rules
# ==============================================================================

.PHONY: all clean debug release legacy

# Default target
all: $(TARGET)

# Link executable
$(TARGET): $(ALL_OBJS) | $(BIN_DIR)
	$(CC) $(ALL_OBJS) -o $(BIN_DIR)/$(TARGET) $(LDFLAGS)
	@echo "Build complete: $(TARGET)"

# Compile core library
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

# Create build directory
$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

# ==============================================================================
# Legacy Build (Original pocneural)
# ==============================================================================

legacy: $(NEURAL_TARGET)

$(NEURAL_TARGET): $(NEURAL_SOURCES)
	$(CC) $(NEURAL_SOURCES) -o $(NEURAL_TARGET) $(CFLAGS) $(LDFLAGS)
	@echo "Legacy build complete: $(NEURAL_TARGET)"

# ==============================================================================
# Build Configurations
# ==============================================================================

# Debug build with symbols and sanitizers
debug: CFLAGS := -Wall -Wextra -g -O0 -std=c11 -fsanitize=address -fsanitize=undefined
debug: LDFLAGS += -fsanitize=address -fsanitize=undefined
debug: clean $(TARGET)
	@echo "Debug build complete"

# Release build with aggressive optimizations
release: CFLAGS := -Wall -Wextra -O3 -march=native -ffast-math -flto -DNDEBUG -std=c11
release: LDFLAGS += -flto
release: clean $(TARGET)
	@echo "Release build complete"

# ==============================================================================
# Utility Targets
# ==============================================================================

# Clean build artifacts
clean:
	rm -rf $(OBJ_DIR)
	rm -f $(TARGET)
	rm -f $(NEURAL_TARGET)
	@echo "Clean complete"

# Show build info
info:
	@echo "C-Neural-Engine Build Configuration"
	@echo "===================================="
	@echo "Compiler:    $(CC)"
	@echo "Flags:       $(CFLAGS)"
	@echo "Linker:      $(LDFLAGS)"
	@echo "Target:      $(TARGET)"
	@echo "Source files:"
	@echo "  Core:      $(CORE_SRCS)"
	@echo "  Data:      $(DATA_SRCS)"
	@echo "  Main:      $(MAIN_SRCS)"

# Help
help:
	@echo "C-Neural-Engine Build System"
	@echo ""
	@echo "Targets:"
	@echo "  make           - Build optimized C-Neural-Engine"
	@echo "  make debug     - Build with debug symbols and sanitizers"
	@echo "  make release   - Build with maximum optimizations"
	@echo "  make legacy    - Build original pocneuralsample"
	@echo "  make clean     - Remove build artifacts"
	@echo "  make info      - Show build configuration"
	@echo "  make help      - Show this help message"

# ==============================================================================
# Dependencies
# ==============================================================================

$(OBJ_DIR)/nn_core.o: nn_core.c nn_core.h
$(OBJ_DIR)/data_loader.o: data_loader.c data_loader.h stb_image.h
$(OBJ_DIR)/main.o: main.c nn_core.h data_loader.h
