
#ifndef NN_CORE_H
#define NN_CORE_H

#include <stddef.h>

typedef struct NeuralNetwork NeuralNetwork;

typedef struct {
  int input_size;
  int hidden_size;
  int output_size;
} NNConfig;

typedef struct {
  int epochs;
  double learning_rate;
  int batch_size;
} NNTrainingConfig;

NeuralNetwork *nn_create(int input_size, int hidden_size, int output_size);

void nn_free(NeuralNetwork *nn);

void nn_forward(NeuralNetwork *nn, const double *input);

void nn_backward(NeuralNetwork *nn, const double *input, const double *target);

void nn_update_weights(NeuralNetwork *nn, double learning_rate, int batch_size);

void nn_zero_gradients(NeuralNetwork *nn);

void nn_train(NeuralNetwork *nn, double **inputs, double **targets,
              int num_samples, const NNTrainingConfig *config, int verbose);

const double *nn_get_output(const NeuralNetwork *nn, int *output_size);

void nn_get_config(const NeuralNetwork *nn, NNConfig *config);

int nn_save(const NeuralNetwork *nn, const char *filename);

int nn_load(NeuralNetwork *nn, const char *filename);

#endif
