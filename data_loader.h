

#ifndef DATA_LOADER_H
#define DATA_LOADER_H

typedef struct {
  double **inputs;
  double **targets;
  int count;
  int input_dim;
  int target_dim;
} DataSet;

DataSet *dataset_create(int max_samples, int input_dim, int target_dim);

void dataset_free(DataSet *ds);

void dataset_shuffle(DataSet *ds);

int load_image_32x32(const char *filepath, double *output);

void char_to_onehot(char c, double *target);

DataSet *load_ocr_dataset(const char *base_dir);

#endif
