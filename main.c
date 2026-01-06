
#include "data_loader.h"
#include "nn_core.h"

#include <stdio.h>
#include <stdlib.h>

#define MODEL_FILE "model.bin"
#define DATASET_DIR "letters"

#define INPUT_SIZE 1024
#define HIDDEN_SIZE 128
#define OUTPUT_SIZE 26

#define EPOCHS 75
#define LEARNING_RATE 0.05
#define BATCH_SIZE 32

#define RANDOM_SEED 442

static int run_inference(NeuralNetwork *nn, const char *image_path) {
  double input[INPUT_SIZE];

  if (load_image_32x32(image_path, input) != 0) {
    fprintf(stderr, "Error: Failed to load image '%s'\n", image_path);
    fprintf(stderr, "Make sure it's a 32x32 pixel image.\n");
    return -1;
  }

  nn_forward(nn, input);

  int output_size;
  const double *output = nn_get_output(nn, &output_size);

  int best_idx = 0;
  for (int i = 1; i < output_size; i++) {
    if (output[i] > output[best_idx]) {
      best_idx = i;
    }
  }

  printf("\n The Letter is: ");
  printf("%c", 'A' + best_idx);
  printf(", with a confidence of: %f\n", output[best_idx]);

  return 0;
}

static int run_training(NeuralNetwork *nn) {
  printf("=== C-Neural-Engine Training Mode ===\n\n");

  printf("Loading dataset from '%s'...\n", DATASET_DIR);
  DataSet *ds = load_ocr_dataset(DATASET_DIR);

  if (!ds || ds->count == 0) {
    fprintf(stderr, "Error: Could not load dataset from '%s'\n", DATASET_DIR);
    fprintf(
        stderr,
        "Make sure the directory exists and contains letter subdirectories.\n");
    if (ds)
      dataset_free(ds);
    return -1;
  }

  printf("\n");

  printf("Shuffling dataset...\n");
  dataset_shuffle(ds);

  NNTrainingConfig train_config = {.epochs = EPOCHS,
                                   .learning_rate = LEARNING_RATE,
                                   .batch_size = BATCH_SIZE};

  printf("\n");

  nn_train(nn, ds->inputs, ds->targets, ds->count, &train_config, 1);

  printf("\n");

  printf("Saving model to '%s'...\n", MODEL_FILE);
  if (nn_save(nn, MODEL_FILE) != 0) {
    fprintf(stderr, "Warning: Failed to save model\n");
  } else {
    printf("Model saved successfully.\n");
  }

  dataset_free(ds);

  return 0;
}

int main(int argc, char *argv[]) {

  srand(RANDOM_SEED);

  NeuralNetwork *nn = nn_create(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE);
  if (!nn) {
    fprintf(stderr, "Error: Failed to allocate neural network\n");
    return 1;
  }

  int ret = 0;

  if (argc >= 2) {
    const char *image_path = argv[1];

    if (nn_load(nn, MODEL_FILE) != 0) {
      fprintf(stderr, "Error: Could not load model '%s'\n", MODEL_FILE);
      fprintf(stderr, "Train a model first by running without arguments.\n");
      nn_free(nn);
      return 1;
    }

    ret = run_inference(nn, image_path);
  }

  else {

    if (nn_load(nn, MODEL_FILE) == 0) {
      printf("Model '%s' already exists and loaded successfully.\n",
             MODEL_FILE);
      printf("To retrain, delete the model file first.\n");
      printf("\nTo run inference: ./ocr-engine <image.png>\n");
    } else {

      ret = run_training(nn);

      if (ret == 0) {
        printf("\nTraining complete!\n");
        printf("Run inference with: ./ocr-engine <image.png>\n");
      }
    }
  }

  nn_free(nn);

  return ret;
}
