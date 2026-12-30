/*
 * SPDX-License-Identifier: MIT
 * Rotor flux and speed of an induction motor with bemf_obsv of the library, unchanged.
 * Sketch of the note im_sensorless_fan.
 */
#ifndef _IM_OBSV_
#define _IM_OBSV_

#include <bemf_obsv.h>

typedef struct im_obsv_s {
	BEMF_OBSV	obsv;		/* observer of the library: ls_norm = sigma*Ls, psi_m_norm written at every step */
	float		kr;			/* Lm/Lr */
	float		lm;			/* Lm [pu] */
	float		alpha;		/* Rr/Lr [pu] = 1/(omega_b*tau_r) */
	float		omega_lim;	/* limit of the estimated speed [pu] */
	float		psi_i;		/* amplitude of the rotor flux from the current model [pu] */
	float		slip;		/* slip, filtered like the speed [pu] */
	/* outputs, at the sample of the currents */
	float		theta;		/* angle of the rotor flux [rad] */
	float		id;			/* current along the flux [pu] */
	float		iq;			/* current that gives torque [pu] */
	float		psi;		/* amplitude of the rotor flux [pu] */
	float		omega_s;	/* speed of the flux [pu] */
	float		omega_r;	/* electrical speed of the rotor [pu] */
} im_obsv_t;
#define IM_OBSV im_obsv_t

void im_obsv_init(volatile IM_OBSV *o, float ts, float omega_bez, float rs, float lsigma, float kr,
		float lm, float alpha, float g, float omega_n, float damping, float f_speed, float omega_lim);
void im_obsv_start(volatile IM_OBSV *o, float omega);
void im_obsv_process(volatile IM_OBSV *o, float u_alpha, float u_beta, float i_alpha, float i_beta);

#endif
