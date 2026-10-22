#ifndef HIL_RUNTIME_H
#define HIL_RUNTIME_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void hil_plant_init(void);
void hil_guard_init(void);
void hil_timing_init(void);
void hil_timing_step(double tet, uint32_t overloads, const double parameters[4], uint8_t packet[168]);
void hil_plant_step(const uint8_t packet[168], double length, const double parameters[10], uint8_t obs[168], uint8_t ack[168], double log[20]);
void hil_guard_step(const uint8_t obs[168], double obs_length, const uint8_t cmd[168], double cmd_length, const uint8_t approved_hash[32], const double parameters[4], uint8_t approved[168], uint8_t ack[168], double log[16]);
#ifdef __cplusplus
}
#endif
#endif
