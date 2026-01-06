
#include "nn_core.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IDX(row, col, num_cols) ((row) * (num_cols) + (col))

struct NeuralNetwork {

  int input_size;
  int hidden_size;
  int output_size;

  double *weights_ih;
  double *weights_ho;
  double *bias_h;
  double *bias_o;

  double *hidden;
  double *output;

  double *output_errors;
  double *hidden_errors;

  double *grad_weights_ih;
  double *grad_weights_ho;
  double *grad_bias_h;
  double *grad_bias_o;
};

static inline double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }

static inline double sigmoid_derivative(double activated_output) {
  return activated_output * (1.0 - activated_output);
}

static void matmul_vec(const double *W, const double *x, const double *b,
                       double *y, int out_dim, int in_dim) {
  for (int i = 0; i < out_dim; i++) {
    double sum = b[i];

    for (int j = 0; j < in_dim; j++) {
      sum += W[IDX(i, j, in_dim)] * x[j];
    }
    y[i] = sum;
  }
}

static void outer_product_accum(double *grad_W, const double *a,
                                const double *b, double alpha, int out_dim,
                                int in_dim) {
  for (int i = 0; i < out_dim; i++) {
    const double a_i = a[i] * alpha;
    for (int j = 0; j < in_dim; j++) {
      grad_W[IDX(i, j, in_dim)] += a_i * b[j];
    }
  }
}

static void vec_accum(double *y, const double *x, double alpha, int dim) {
  for (int i = 0; i < dim; i++) {
    y[i] += alpha * x[i];
  }
}

static void matmul_transpose_vec(const double *W, const double *x, double *y,
                                 int rows, int cols) {

  memset(y, 0, cols * sizeof(double));

  for (int i = 0; i < rows; i++) {
    const double x_i = x[i];
    for (int j = 0; j < cols; j++) {
      y[j] += W[IDX(i, j, cols)] * x_i;
    }
  }
}

NeuralNetwork *nn_create(int input_size, int hidden_size, int output_size) {
  NeuralNetwork *nn = (NeuralNetwork *)malloc(sizeof(NeuralNetwork));
  if (!nn)
    return NULL;

  nn->input_size = input_size;
  nn->hidden_size = hidden_size;
  nn->output_size = output_size;

  size_t weights_ih_size = hidden_size * input_size;
  size_t weights_ho_size = output_size * hidden_size;

  nn->weights_ih = (double *)malloc(weights_ih_size * sizeof(double));
  nn->weights_ho = (double *)malloc(weights_ho_size * sizeof(double));
  nn->bias_h = (double *)calloc(hidden_size, sizeof(double));
  nn->bias_o = (double *)calloc(output_size, sizeof(double));

  nn->hidden = (double *)malloc(hidden_size * sizeof(double));
  nn->output = (double *)malloc(output_size * sizeof(double));

  nn->output_errors = (double *)malloc(output_size * sizeof(double));
  nn->hidden_errors = (double *)malloc(hidden_size * sizeof(double));

  nn->grad_weights_ih = (double *)calloc(weights_ih_size, sizeof(double));
  nn->grad_weights_ho = (double *)calloc(weights_ho_size, sizeof(double));
  nn->grad_bias_h = (double *)calloc(hidden_size, sizeof(double));
  nn->grad_bias_o = (double *)calloc(output_size, sizeof(double));

  if (!nn->weights_ih || !nn->weights_ho || !nn->bias_h || !nn->bias_o ||
      !nn->hidden || !nn->output || !nn->output_errors || !nn->hidden_errors ||
      !nn->grad_weights_ih || !nn->grad_weights_ho || !nn->grad_bias_h ||
      !nn->grad_bias_o) {
    nn_free(nn);
    return NULL;
  }

  double scale_ih = 1.0 / sqrt((double)input_size);
  double scale_ho = 1.0 / sqrt((double)hidden_size);

  for (size_t i = 0; i < weights_ih_size; i++) {
    nn->weights_ih[i] = (((double)rand() / RAND_MAX) * 2.0 - 1.0) * scale_ih;
  }

  for (size_t i = 0; i < weights_ho_size; i++) {
    nn->weights_ho[i] = (((double)rand() / RAND_MAX) * 2.0 - 1.0) * scale_ho;
  }

  return nn;
}

void nn_free(NeuralNetwork *nn) {
  if (!nn)
    return;

  free(nn->weights_ih);
  free(nn->weights_ho);
  free(nn->bias_h);
  free(nn->bias_o);
  free(nn->hidden);
  free(nn->output);
  free(nn->output_errors);
  free(nn->hidden_errors);
  free(nn->grad_weights_ih);
  free(nn->grad_weights_ho);
  free(nn->grad_bias_h);
  free(nn->grad_bias_o);
  free(nn);
}

void nn_forward(NeuralNetwork *nn, const double *input) {

  matmul_vec(nn->weights_ih, input, nn->bias_h, nn->hidden, nn->hidden_size,
             nn->input_size);

  for (int i = 0; i < nn->hidden_size; i++) {
    nn->hidden[i] = sigmoid(nn->hidden[i]);
  }

  matmul_vec(nn->weights_ho, nn->hidden, nn->bias_o, nn->output,
             nn->output_size, nn->hidden_size);

  for (int i = 0; i < nn->output_size; i++) {
    nn->output[i] = sigmoid(nn->output[i]);
  }
}

void nn_backward(NeuralNetwork *nn, const double *input, const double *target) {

  for (int i = 0; i < nn->output_size; i++) {
    double error = target[i] - nn->output[i];
    nn->output_errors[i] = error * sigmoid_derivative(nn->output[i]);
  }

  matmul_transpose_vec(nn->weights_ho, nn->output_errors, nn->hidden_errors,
                       nn->output_size, nn->hidden_size);

  for (int i = 0; i < nn->hidden_size; i++) {
    nn->hidden_errors[i] *= sigmoid_derivative(nn->hidden[i]);
  }

  outer_product_accum(nn->grad_weights_ho, nn->output_errors, nn->hidden, 1.0,
                      nn->output_size, nn->hidden_size);

  vec_accum(nn->grad_bias_o, nn->output_errors, 1.0, nn->output_size);

  outer_product_accum(nn->grad_weights_ih, nn->hidden_errors, input, 1.0,
                      nn->hidden_size, nn->input_size);

  vec_accum(nn->grad_bias_h, nn->hidden_errors, 1.0, nn->hidden_size);
}

void nn_update_weights(NeuralNetwork *nn, double learning_rate,
                       int batch_size) {

  double scale = learning_rate / batch_size;

  size_t weights_ih_size = nn->hidden_size * nn->input_size;
  size_t weights_ho_size = nn->output_size * nn->hidden_size;

  for (size_t i = 0; i < weights_ih_size; i++) {
    nn->weights_ih[i] += scale * nn->grad_weights_ih[i];
  }

  for (size_t i = 0; i < weights_ho_size; i++) {
    nn->weights_ho[i] += scale * nn->grad_weights_ho[i];
  }

  for (int i = 0; i < nn->hidden_size; i++) {
    nn->bias_h[i] += scale * nn->grad_bias_h[i];
  }

  for (int i = 0; i < nn->output_size; i++) {
    nn->bias_o[i] += scale * nn->grad_bias_o[i];
  }
}

void nn_zero_gradients(NeuralNetwork *nn) {
  size_t weights_ih_size = nn->hidden_size * nn->input_size;
  size_t weights_ho_size = nn->output_size * nn->hidden_size;

  memset(nn->grad_weights_ih, 0, weights_ih_size * sizeof(double));
  memset(nn->grad_weights_ho, 0, weights_ho_size * sizeof(double));
  memset(nn->grad_bias_h, 0, nn->hidden_size * sizeof(double));
  memset(nn->grad_bias_o, 0, nn->output_size * sizeof(double));
}

void nn_train(NeuralNetwork *nn, double **inputs, double **targets,
              int num_samples, const NNTrainingConfig *config, int verbose) {
  const int epochs = config->epochs;
  const double lr = config->learning_rate;
  const int batch_size = config->batch_size;

  if (verbose) {
    printf("Training on %d samples for %d epochs (batch_size=%d, lr=%.4f)...\n",
           num_samples, epochs, batch_size, lr);
  }

  for (int epoch = 0; epoch < epochs; epoch++) {
    double total_loss = 0.0;

    for (int i = 0; i < num_samples; i++) {

      nn_forward(nn, inputs[i]);

      for (int k = 0; k < nn->output_size; k++) {
        double diff = targets[i][k] - nn->output[k];
        total_loss += diff * diff;
      }

      nn_backward(nn, inputs[i], targets[i]);

      if (((i + 1) % batch_size == 0) || (i == num_samples - 1)) {
        int actual_batch =
            ((i + 1) % batch_size == 0) ? batch_size : ((i % batch_size) + 1);
        nn_update_weights(nn, lr, actual_batch);
        nn_zero_gradients(nn);
      }
    }

    if (verbose && ((epoch + 1) % 1 == 0 || epoch == 0)) {
      printf("Epoch %d/%d - Loss: %.4f\n", epoch + 1, epochs,
             total_loss / num_samples);
    }
  }
}

const double *nn_get_output(const NeuralNetwork *nn, int *output_size) {
  if (output_size) {
    *output_size = nn->output_size;
  }
  return nn->output;
}

void nn_get_config(const NeuralNetwork *nn, NNConfig *config) {
  config->input_size = nn->input_size;
  config->hidden_size = nn->hidden_size;
  config->output_size = nn->output_size;
}

int nn_save(const NeuralNetwork *nn, const char *filename) {
  FILE *f = fopen(filename, "wb");
  if (!f)
    return -1;

  fwrite(&nn->input_size, sizeof(int), 1, f);
  fwrite(&nn->hidden_size, sizeof(int), 1, f);
  fwrite(&nn->output_size, sizeof(int), 1, f);

  size_t weights_ih_size = nn->hidden_size * nn->input_size;
  size_t weights_ho_size = nn->output_size * nn->hidden_size;

  fwrite(nn->weights_ih, sizeof(double), weights_ih_size, f);
  fwrite(nn->weights_ho, sizeof(double), weights_ho_size, f);
  fwrite(nn->bias_h, sizeof(double), nn->hidden_size, f);
  fwrite(nn->bias_o, sizeof(double), nn->output_size, f);

  fclose(f);
  return 0;
}

int nn_load(NeuralNetwork *nn, const char *filename) {
  FILE *f = fopen(filename, "rb");
  if (!f)
    return -1;

  int input_size, hidden_size, output_size;
  fread(&input_size, sizeof(int), 1, f);
  fread(&hidden_size, sizeof(int), 1, f);
  fread(&output_size, sizeof(int), 1, f);

  if (input_size != nn->input_size || hidden_size != nn->hidden_size ||
      output_size != nn->output_size) {
    fclose(f);
    return -1;
  }

  size_t weights_ih_size = nn->hidden_size * nn->input_size;
  size_t weights_ho_size = nn->output_size * nn->hidden_size;

  fread(nn->weights_ih, sizeof(double), weights_ih_size, f);
  fread(nn->weights_ho, sizeof(double), weights_ho_size, f);
  fread(nn->bias_h, sizeof(double), nn->hidden_size, f);
  fread(nn->bias_o, sizeof(double), nn->output_size, f);

  fclose(f);
  return 0;
}
