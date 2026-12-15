/* KETJU function declarations; included at the end of core/proto.h */
#ifndef KETJU_PROTO_H
#define KETJU_PROTO_H
int ketju_register_params(char (*tag)[50], void **addr, int *id, int nt, int maxtags, int type_real, int type_int);
int ketju_param_default(const char *tag);
void ketju_check_params(void);
void ketju_init_particle(int i);
void kj_mstar_release_device_state(void);
#ifdef TEST_KETJU_MSTAR_PAIR
void ketju_test_mstar_pair(void);
#endif
#endif
